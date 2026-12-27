"""Checks that the limits of the gate notice wrong results. Exits 1 when one does not.

`selfcheck.py [--only 'page_*'] [--build head-pool]`: every kernel with a rule in `accuracy.py` runs once at 150 dpi
and is compared with itself, once unchanged, which must pass, and once per kind of damage, which must miss.
`--no-outputs` runs only the checks that need no binaries.
"""
import argparse
import sys

import accuracy
import cells
import gate
import report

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
    ("page_panorama", [1240, 1754, 240], [1240, 1747, 240], False),
]
ERRORS = [
    ({"error": "Frames 0 and 1 share too few features"}, True),
    ({"error": "OpenCV: exit 1"}, False),
    ({"error": "unavailable at this ref: page_hough"}, False),
]


def digest(numbers):
    return dict(w=len(numbers), h=0, mean=sum(numbers) / len(numbers))


def number_checks():
    for kernel, a, b, same in NUMBERS:
        yield f"parity {kernel} {a} {b}", gate.parity(kernel, digest(a), digest(b)) == same
    for row, lost in ERRORS:
        yield f"loss {row['error']}", report.cell({"head": [row, None]})[1] == lost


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
            if "failed" in found:
                # Without an output there is nothing to damage; `accuracy.py` reports the cell as a miss.
                print("n/a ", name, " ".join(found["failed"].split()))
                continue
            yield f"{name}: {measured(kernel, found)}", accuracy.judge(kernel, found)["ok"] == (damage == "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--build", default="head-pool")
    ap.add_argument("--no-outputs", action="store_true")
    a = ap.parse_args()
    checks = list(number_checks())
    if not a.no_outputs:
        checks += output_checks(a.build, a.only)
    for name, good in checks:
        print("ok  " if good else "FAIL", name)
    sys.exit(0 if all(good for _, good in checks) else 1)


if __name__ == "__main__":
    main()
