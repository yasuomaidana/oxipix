"""Compares the whole outputs of oxipix and OpenCV for the `page_*` cells. No timing, so it can run on a busy machine.

`accuracy.py --builds head-pool,head-nopool --only 'page_*'` writes `<out>/accuracy.jsonl` and prints one line per
cell and build: the worst of the threading modes `one`, `all` and `direct`. A miss, or a side that returns an error
for an input, is a row with `"ok": false`, not a failure of the script. `selfcheck.py` checks that the limits notice a
wrong output.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

import cells

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


class Rule(NamedTuple):
    text: str
    # The most each field may be. The first one over its limit is the published value, else the first one.
    most: dict
    # Further measured numbers that are published beside the value.
    note: str = ""


# 5 % of the grey range is 12 levels.
EXACT = Rule("identical", {"off": 0.0})
LEVELS = Rule("every sample within 12 levels", {"max": 12.0}, "99.9th percentile {p999:.0f}")
# OpenCV fades the outermost pixel of the source into the border and oxipix cuts it off (`undistort` documents it, the
# warps do not). A pixel is left out only if it shows that edge of the source and the two sides differ in opacity.
WARP = Rule("every sample within 12 levels, but for at most 0.5 % of the pixels: those on the edge of the source that "
            "differ in opacity", {"inner": 12.0, "edge": 0.005}, "left out {edge:.3%}; all pixels, 99.9th percentile "
            "{p999:.0f}, largest {max:.0f}")
# A deskew reads the 100 strongest lines and no others.
LINES = Rule("the 100 strongest lines are the same", {"top": 0.0}, "of all lines {off:.1%} differ")
# Every line that is found, with its votes. The order is not compared.
FINE = Rule("the same lines with the same votes", {"off": 0.0})
SHARE = Rule("at most 5 % of the bits differ", {"off": 0.05})
# Neither side promises how it numbers components, nor in which order, from which point and which way round it follows
# contours, so these are matched first.
COMPONENTS = Rule("every pixel has the same component, whatever its number, and every component the same box, area and "
                  "centre", {"pixels": 0.0, "off": 0.0}, "{renumbered} numbered otherwise")
CONTOURS = Rule("the same contours, each with the same area, box and points, whatever its start and direction",
                {"off": 0.0}, "{turned:.1%} start or run otherwise")
RELATIVE = Rule("every number within 5 %; equal counts do not prove equal paths", {"rel": 0.05})
ONE = Rule("at most 1 apart", {"max": 1.0})
# Against the picture the frames were cut from, because neither side is the truth. OpenCV's numbers are only shown.
PLACED = Rule("content within 1 pixel of its true place, 99.9 % of samples within 12 levels, every sample within 12 "
              "levels of the true picture within 1 pixel, canvas within 1 pixel",
              {"corner": 1.0, "source": 12.0, "far": 12.0, "resized": 1.0},
              "99.9th percentile {source}, farthest sample {far}, canvas {canvas}, true {true_canvas}; OpenCV "
              "{cv_corner} px, {cv_source}, {cv_far}, {cv_canvas}")
# The known answer is an error, whatever OpenCV does.
REFUSED = Rule("two halves of a page without overlap are refused: 0, a wrong stitch is 1", {"stitched": 0.0},
               "OpenCV {cv_stitched:.0f}")

RULES = [
    # Byte-exact by the documentation of the function, or because the operation has only one right answer.
    (EXACT, ["page_median3", "page_open1", "page_close1", "page_crop", "page_dewarp", "page_planes",
             "page_measures", "page_phash", "page_otsu", "page_otsu_level",
             "page_drift", "page_resize_1_2", "page_resize_2_1", "page_resize_3_2"]),
    (LEVELS, ["page_gray", "page_box15", "page_clahe", "page_unsharp", "page_laplacian", "page_stitch_down",
              "page_stitch_across", "page_stitch_frames"]),
    (WARP, ["page_skew", "page_undistort", "page_unwarp"]),
    (LINES, ["page_hough"]),
    (FINE, ["page_hough_fine"]),
    (SHARE, ["page_dhash"]),
    (COMPONENTS, ["page_components4", "page_components8"]),
    (CONTOURS, ["page_contours"]),
    (RELATIVE, ["page_vectorize"]),
    (ONE, ["page_otsu_vectorize", "page_overlap"]),
    (PLACED, ["page_panorama", "page_panorama_scene"]),
    (REFUSED, ["page_panorama_apart"]),
]
RULE_OF = {kernel: rule for rule, kernels in RULES for kernel in kernels}


def output(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(out.stderr.strip()[-300:] or f"exit {out.returncode}")
    return out.stdout


# Beside a picture for which OpenCV itself has two answers at most one level apart: `compare::reference` finds it.
SPLIT = "OpenCV differs between its thread modes, compared with all threads"


def judge(kernel, found):
    """`found` with the published value, the rule and whether it passes."""
    rule = RULE_OF[kernel]
    row = dict(found, rule=rule.text, nearest=cells.is_nearest(kernel))
    if "error" in found or "failed" in found:
        return dict(row, ok=False)
    over = [name for name, most in rule.most.items() if found[name] > most]
    field = next(iter(over or rule.most))
    note = rule.note.format(**found)
    if any(found.get(f"cv_{name}", 0) > most for name, most in rule.most.items()):
        note += "; OpenCV itself misses the limit"
    if found.get("mute"):
        note += "; proves nothing: this ref also refuses pages of text that overlap"
    if found.get("split"):
        note = "; ".join(filter(None, [note, SPLIT]))
    return dict(row, field=field, value=found[field], limit=rule.most[field], note=note,
                ok=not over)


def attempt(measure):
    """What the command measured, or why it failed."""
    try:
        return json.loads(output(measure))
    except Exception as e:
        return dict(failed=str(e))


def severity(row):
    """Sorts the worst row first: an error of oxipix, a miss, a failure of OpenCV, a pass; then the larger value."""
    if "value" not in row:
        return (2 if row.get("failed", "").startswith("OpenCV:") else 0), 0
    return (3 if row["ok"] else 1), -row["value"]


def shown(row):
    return f"{row['field']} {row['value']:.3g}" if "value" in row else "error"


def across(by):
    """The worst of the rows of the threading modes, with a note where they differ."""
    row = dict(min(by.values(), key=severity), modes=list(by), split=max(r.get("split", 0) for r in by.values()))
    if row["split"] and SPLIT not in row.get("note", ""):
        row["note"] = "; ".join(filter(None, [row.get("note"), SPLIT]))
    if len(set(map(shown, by.values()))) > 1:
        each = "by mode: " + ", ".join(f"{mode} {shown(r)}" for mode, r in by.items())
        row["note"] = "; ".join(filter(None, [row.get("note"), each]))
    return row


def compare(builds, kernel, size):
    """One row per build, of the worst threading mode. OpenCV runs once with one thread and once with all."""
    with tempfile.TemporaryDirectory() as scratch:
        raws, failed = {}, {}
        for threads in ("one", "all"):
            raws[threads] = Path(scratch) / f"{threads}.raw"
            try:
                output([ROOT / "bin/gate_cpp", DATA, kernel, size, "dump", raws[threads], threads])
            except Exception as e:
                failed[threads] = dict(failed=f"OpenCV: {e}")

        def found(build, mode):
            threads = cells.opencv_mode(mode)
            command = [ROOT / f"bin/ox_{build}", "compare", DATA, kernel, size, raws[threads], mode, raws["all"]]
            return failed.get(threads) or failed.get("all") or attempt(command)

        return [dict(kernel=kernel, size=size, build=b, **across({m: judge(kernel, found(b, m)) for m in cells.MODES}))
                for b in builds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--builds", default="head-pool", help="comma list")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th kernel and size pair, from the i-th")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    part, parts = map(int, a.shard.split("/"))
    wanted = [pair for pair in cells.pairs(a.only)[part::parts] if pair[0] in RULE_OF]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "accuracy.jsonl", "w") as out:
        for row in (row for pair in wanted for row in compare(a.builds.split(","), *pair)):
            out.write(json.dumps(row) + "\n")
            print("MISS" if not row["ok"] else "n/a " if row.get("mute") else "ok  ", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
