"""Checks that the limits of the gate notice wrong results. Exits 1 when one does not.

`selfcheck.py [--only 'page_*'] [--build head-pool]`: every kernel with a rule in `accuracy.py` runs once at 150 dpi
and is compared with itself, once unchanged, which must pass, and once per kind of damage, which must not. `same` is the
right answer in another form, and must pass too.
A command that fails is a failed check, unless the measured ref lacks the kernel. `--no-outputs` runs only the
checks that need no binaries.
"""
import argparse
import json
import re
import sys

import accuracy
import cells
import gate
import report
import tally

# The damage each rule must notice; `src/damage.rs` describes them. A panorama always meets a blank opponent, so that
# no limit may depend on how good OpenCV is.
DAMAGE = {rule.text: kinds for rule, kinds in [
    (accuracy.EXACT, ["one"]), (accuracy.LEVELS, ["shift", "row", "seam", "block"]),
    (accuracy.WARP, ["shift", "alpha", "row", "seam", "block", "hole"]), (accuracy.LINES, ["one", "rotate"]),
    (accuracy.SHARE, ["more"]), (accuracy.COMPONENTS, ["one", "pixel", "swap", "same"]),
    (accuracy.CONTOURS, ["one", "point", "lost", "extra", "same"]), (accuracy.RELATIVE, ["more"]),
    (accuracy.ONE, ["one"]),
    (accuracy.PLACED, ["shift", "blank", "seam", "block", "taller"]),
    (accuracy.REFUSED, ["one", "mute"])]}

# Kinds of "damage" that leave the answer right.
RIGHT = ("none", "same")
# Kernels that work pixel by pixel or on machine words of them, which an even width does not test.
PIXELS = ["page_gray", "page_otsu", "page_otsu_level", "page_planes", "page_box15", "page_clahe", "page_median3",
          "page_open1", "page_close1", "page_unsharp", "page_laplacian", "page_components4", "page_components8",
          "page_contours", "page_skew", "page_undistort", "page_unwarp", "page_crop", "page_dewarp", "page_resize_1_2",
          "page_resize_2_1", "page_resize_3_2", "page_stitch_down", "page_stitch_across", "page_stitch_frames"]

# (kernel, OpenCV's numbers, oxipix's numbers, whether they agree)
NUMBERS = [
    ("ssim", [0.95], [0.10], False),
    ("ssim", [0.95], [0.9505], True),
    ("page_drift", [3], [2], False),
    ("page_drift", [3], [3], True),
    ("page_otsu_level", [128], [129], False),
    ("page_otsu_vectorize", [128], [130], False),
    ("page_overlap", [350], [352], False),
    ("page_overlap", [350], [351], True),
    ("page_overlap_proof", [350, 3], [351, 3], False),
    ("page_overlap_proof", [350, 3], [350, 2], False),
    ("page_overlap_proof", [350, 3], [350, 3], True),
    ("page_vectorize", [2632, 15264], [2614, 38180], False),
    ("page_vectorize", [2632, 15264], [3200, 14696], False),
    ("page_panorama", [1240, 1754, 240], [1240, 1747, 240], False),
    ("page_panorama", [1240, 1754, 240], [1250, 1744, 240], False),
]
ERRORS = [
    ({"error": "Frames 0 and 1 share too few features"}, True),
    ({"error": "OpenCV: exit 1"}, False),
    ({"error": "unavailable at this ref: page_hough"}, False),
]


def timed(r, **more):
    """A row as the gate writes it: two times and their ratio."""
    return dict(ox_ms=r, ocv_ms=1.0, r=r, parity=True, **more)


FAST, SLOW = timed(0.9), timed(1.3)
CRASH, OPENCV = {"error": "panic"}, {"error": "OpenCV: exit 1"}
# (first run, re-run, state of the cell)
RUNS = [
    (FAST, None, tally.PASS), (SLOW, timed(1.0), tally.UNCONFIRMED), (SLOW, timed(1.05), tally.UNCONFIRMED),
    (SLOW, timed(1.0501), tally.MISS), (timed(1.05), None, tally.PASS), (timed(1.0501), None, tally.MISS),
    (timed(1.0501), FAST, tally.UNCONFIRMED), (SLOW, SLOW, tally.MISS), (SLOW, None, tally.MISS),
    (SLOW, CRASH, tally.MISS), (SLOW, OPENCV, tally.MISS), (CRASH, None, tally.ERROR), (OPENCV, None, tally.UNMEASURED),
    ({"error": "unavailable at this ref: canny"}, None, tally.UNMEASURED),
    ({"error": "panicked: memory unavailable"}, None, tally.ERROR), (None, None, tally.UNMEASURED),
    (dict(FAST, parity=False), None, tally.UNMEASURED), (dict(SLOW, parity=False), SLOW, tally.UNMEASURED),
    ({"r": None, "ox_ms": 0.0, "ocv_ms": 0.0, "parity": True}, None, tally.UNMEASURED),
    (dict(SLOW, parity=False), timed(1.0), tally.UNMEASURED),
]
# (ratio, how the table prints it): never on the other side of the bar.
PRINTED = [(1.0504, "1.0504"), (1.0496, "1.05"), (1.3, "1.30"), (1.05, "1.05"), (1.051, "1.051")]


def digest(numbers):
    return dict(w=len(numbers), h=0, mean=sum(numbers) / len(numbers), values=numbers)


def number_checks():
    for kernel, a, b, same in NUMBERS:
        yield f"parity {kernel} {a} {b}", gate.parity(kernel, digest(a), digest(b)) == same
    for row, lost in ERRORS:
        yield f"loss {row['error']}", report.cell({"head": [row, None]})[1] == lost


def total_checks():
    for first, again, state in RUNS:
        yield f"state {first} {again}: {state}", tally.time_state([first, again])[0] == state
    good = dict(kernel="page_gray", modes=list(cells.MODES), **accuracy.judge("page_gray", {"max": 1, "p999": 1}))
    outputs = [(good, tally.PASS), (dict(good, modes=["direct"]), tally.UNMEASURED),
               (dict(good, ok=False), tally.MISS), (dict(good, rule="old"), tally.UNMEASURED),
               (dict(good, failed="OpenCV: exit 1"), tally.UNMEASURED), (dict(good, failed="panic"), tally.ERROR),
               (None, tally.UNMEASURED)]
    for row, state in outputs:
        key = ("macos-arm64", "pool", "page_gray", cells.A4)
        found = {(*key, "one"): {"head": [FAST, None]}}
        states = tally.judge(found, {key: row}, [key[:2]], "page_gray")
        yield f"fast with output {state}", states["both"][(*key, "one")][0] == state
        yield f"no time with output {state}", states["time"][(*key, "all")][0] == tally.UNMEASURED


def print_checks():
    for r, text in PRINTED:
        yield f"{r} is printed as {text}", tally.shown(r) == text
    none = {"head": [{"r": None, "ox_ms": 0.0, "ocv_ms": 0.0, "parity": True}, None]}
    yield "a cell without a ratio does not stop the table", report.cell(none) == ("no ratio", False, False)


def feature_checks():
    """A feature of the harness turns on the feature of that name in every oxipix crate that has one. Without it the
    cells of that crate do not compile and read as "the ref lacks the API"."""
    manifest = (accuracy.ROOT / "Cargo.toml").read_text()
    for crate in sorted(set(re.findall(r"^(oxipix-[a-z]+) = ", manifest, re.M))):
        theirs = (accuracy.ROOT / "../../crates" / crate / "Cargo.toml").read_text()
        for feature in ("apple-pool", "fft"):
            if re.search(rf"^{feature} = ", theirs, re.M):
                line = re.search(rf"^{feature} = (.*)$", manifest, re.M).group(1)
                yield f"feature {feature} reaches {crate}", f'"{crate}/{feature}"' in line


def mode_checks():
    """An output that is wrong in one threading mode only."""
    real = accuracy.output
    for wrong in cells.MODES:
        accuracy.output = lambda cmd: json.dumps({"max": 200 if wrong in cmd[5:] else 1, "p999": 1})
        yield f"wrong output in mode {wrong} only", not accuracy.compare(["head-pool"], "page_gray", cells.A4)[0]["ok"]
    accuracy.output = real


def mark_checks():
    """A cell for which OpenCV has two answers carries the mark in both tables and in the totals."""
    split = accuracy.judge("page_gray", {"max": 1, "p999": 1, "split": 1})
    by = {mode: accuracy.judge("page_gray", {"max": 2, "p999": 1, "split": 0}) for mode in cells.MODES}
    row = dict(accuracy.across(dict(by, one=split)), kernel="page_gray")
    key = ("macos-arm64", "pool", "page_gray", cells.A4)
    states = tally.judge({}, {key: row}, [key[:2]], "page_gray")
    marked = report.splits({key: row})
    yield "mark in the output table", accuracy.SPLIT in report.difference(row)
    yield "mark in the ratio table", "‡" in report.output_mark(states, key, marked)
    yield "mark in the totals", f"{accuracy.SPLIT} (‡): 1 of" in tally.render(states, [], marked)


def cell_checks():
    for kernel in ("page_crop", "page_planes"):
        yield f"{kernel} is marked as nearest pipeline", cells.is_nearest(kernel)
    for kernel in PIXELS:
        odd = [size for name, size in cells.pairs(kernel) if int(size.split("x")[0]) % 2]
        yield f"{kernel} at an odd width", bool(odd)


def measured(kernel, found):
    """The numbers the rule limits, each with its limit."""
    return ", ".join(f"{field} {found[field]:.3g} (limit {most:g})"
                     for field, most in accuracy.RULE_OF[kernel].most.items())


def passes(kernel, found):
    return tally.output_state(dict(kernel=kernel, modes=cells.MODES, **accuracy.judge(kernel, found)))[0] == tally.PASS


# (damage of our output, damage of OpenCV's output with one thread, whether ours passes). OpenCV's output with all
# threads is undamaged. These run on a picture that must be identical.
SPLIT = [("none", "more", True), ("next", "more", False), ("more", "more", False), ("none", "two", False)]


def split_checks(build):
    """OpenCV gives one answer with one thread and another one with all."""
    kernel = "page_resize_2_1"
    for damage, alone, right in SPLIT:
        binary = accuracy.ROOT / f"bin/ox_{build}"
        found = accuracy.attempt([binary, "selfcheck", accuracy.DATA, kernel, cells.A4, damage, alone])
        name = f"{kernel} {damage}, OpenCV with one thread {alone}"
        if "unavailable at this ref" in found.get("failed", ""):
            print("n/a ", name)
        else:
            yield f"{name}: {found}", "failed" not in found and passes(kernel, found) == right


def output_checks(build, only):
    for kernel in dict.fromkeys(k for k, _ in cells.pairs(only) if k in accuracy.RULE_OF):
        for damage in ["none"] + DAMAGE[accuracy.RULE_OF[kernel].text]:
            binary = accuracy.ROOT / f"bin/ox_{build}"
            found = accuracy.attempt([binary, "selfcheck", accuracy.DATA, kernel, cells.A4, damage])
            name = f"{kernel} {damage}"
            failed = " ".join(found.get("failed", "").split())
            if "unavailable at this ref" in failed:
                print("n/a ", name, failed)
            elif failed:
                yield f"{name}: {failed}", False
            else:
                yield f"{name}: {measured(kernel, found)}", passes(kernel, found) == (damage in RIGHT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--build", default="head-pool")
    ap.add_argument("--no-outputs", action="store_true")
    a = ap.parse_args()
    checks = [*number_checks(), *total_checks(), *print_checks(), *feature_checks(), *mode_checks(), *mark_checks(),
              *cell_checks()]
    if not a.no_outputs:
        checks += split_checks(a.build)
        checks += output_checks(a.build, a.only)
    for name, good in checks:
        print("ok  " if good else "FAIL", name)
    sys.exit(0 if all(good for _, good in checks) else 1)


if __name__ == "__main__":
    main()
