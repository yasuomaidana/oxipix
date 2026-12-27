"""Checks that the limits of the gate notice wrong results. Exits 1 when one does not.

`selfcheck.py [--only 'page_*'] [--build head-pool]`: every kernel with a rule in `accuracy.py` runs once at 150 dpi
and is compared with itself, once unchanged, which must pass, and once per kind of damage, which must miss.
A command that fails is a failed check, unless the measured ref lacks the kernel. `--no-outputs` runs only the
checks that need no binaries.
"""
import argparse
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
    (accuracy.SHARE, ["more"]), (accuracy.FOUND, ["more", "lost", "extra"]), (accuracy.RELATIVE, ["more"]),
    (accuracy.ONE, ["one"]), (accuracy.PLACED, ["shift", "blank", "seam", "block", "taller"]),
    (accuracy.REFUSED, ["one"])]}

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


FAST, SLOW = {"r": 0.9, "parity": True}, {"r": 1.3, "parity": True}
CRASH, OPENCV = {"error": "panic"}, {"error": "OpenCV: exit 1"}
# (kernel, first run, re-run, state of the cell)
RUNS = [
    ("canny", FAST, None, tally.PASS), ("canny", SLOW, {"r": 1.0}, tally.PASS), ("canny", SLOW, SLOW, tally.MISS),
    ("canny", SLOW, None, tally.MISS), ("canny", SLOW, CRASH, tally.MISS), ("canny", SLOW, OPENCV, tally.MISS),
    ("canny", CRASH, None, tally.ERROR), ("canny", OPENCV, None, tally.UNMEASURED),
    ("canny", {"error": "unavailable at this ref: canny"}, None, tally.UNMEASURED),
    ("canny", None, None, tally.UNMEASURED), ("canny", dict(FAST, parity=False), None, tally.UNMEASURED),
]


def digest(numbers):
    return dict(w=len(numbers), h=0, mean=sum(numbers) / len(numbers), values=numbers)


def number_checks():
    for kernel, a, b, same in NUMBERS:
        yield f"parity {kernel} {a} {b}", gate.parity(kernel, digest(a), digest(b)) == same
    for row, lost in ERRORS:
        yield f"loss {row['error']}", report.cell({"head": [row, None]})[1] == lost


def total_checks():
    for kernel, first, again, state in RUNS:
        yield f"state {first} {again}: {state}", tally.time_state(kernel, [first, again])[0] == state
    good = dict(kernel="page_gray", **accuracy.judge("page_gray", {"max": 1, "p999": 1}))
    outputs = [(good, tally.PASS), (dict(good, ok=False), tally.MISS), (dict(good, rule="old"), tally.UNMEASURED),
               (dict(good, failed="OpenCV: exit 1"), tally.UNMEASURED), (dict(good, failed="panic"), tally.ERROR),
               (None, tally.UNMEASURED)]
    for row, state in outputs:
        key = ("macos-arm64", "pool", "page_gray", cells.A4)
        found = {(*key, "one"): {"head": [FAST, None]}}
        states = tally.judge(found, {key: row}, [key[:2]], "page_gray")
        yield f"fast with output {state}", states["both"][(*key, "one")][0] == state
        yield f"no time with output {state}", states["time"][(*key, "all")][0] == tally.UNMEASURED


def measured(kernel, found):
    """The numbers the rule limits, each with its limit."""
    return ", ".join(f"{field} {found[field]:.3g} (limit {most:g})"
                     for field, most in accuracy.RULE_OF[kernel].most.items())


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
                yield f"{name}: {measured(kernel, found)}", accuracy.judge(kernel, found)["ok"] == (damage == "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--build", default="head-pool")
    ap.add_argument("--no-outputs", action="store_true")
    a = ap.parse_args()
    checks = [*number_checks(), *total_checks()]
    if not a.no_outputs:
        checks += output_checks(a.build, a.only)
    for name, good in checks:
        print("ok  " if good else "FAIL", name)
    sys.exit(0 if all(good for _, good in checks) else 1)


if __name__ == "__main__":
    main()
