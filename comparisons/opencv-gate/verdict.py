"""The one place that turns two measured times into a ratio, a printed number and a verdict.

`report.py` (the summary of a run) and `table.py` (the tables of the READMEs) both use it, so that a cell cannot
read differently in two places. Everything here works on the unrounded times of a row of `raw.jsonl`.
"""

# oxipix time / OpenCV time at or below this is "not slower" (ADR-0006).
BAR = 1.05
# From the worst verdict to the best; a group of cells takes the first one that any of its cells has.
ORDER = ["slower", "mismatch", "error", "missing", "unconfirmed", "parity", "faster", "n/a"]
# The verdicts that count as "within the bar".
WITHIN = ("parity", "faster")


def ratio(row):
    """oxipix time / OpenCV time of a row, from its unrounded times; None for a row without both."""
    if not row or "error" in row:
        return None
    ours, theirs = row.get("ox_ms"), row.get("ocv_ms")
    return ours / theirs if ours is not None and theirs else None


def confirmed(first, second):
    """Whether a ratio above the bar stands: the first reading is above, and no second reading is at or below it.

    A missing second reading does not clear the first: a job that stops before its re-runs must not hide a cell.
    """
    return first is not None and first > BAR and not (second is not None and second <= BAR)


def failure(first):
    """The verdict of a cell that has no usable ratio, or None."""
    if first is None:
        return "missing"
    if "error" in first:
        return "n/a" if "unavailable" in first["error"] else "error"
    if ratio(first) is None:
        return "error"
    return None if first.get("parity", True) else "mismatch"


def verdict(first, again=None):
    """The verdict of one cell from its first row and the row of its re-run (None when it was not run again).

    `slower`: above the bar, and the re-run does not contradict it. `unconfirmed`: above the bar once and at or
    below it in the re-run; this is neither a pass nor a failure, because taking the better of two readings is
    biased towards passing. `parity`: from 1.0 to the bar. `faster`: below 1.0. `mismatch`: the two sides did
    different work, so the ratio is not a speed verdict. `n/a`: the ref lacks the API. `missing`: no row at all.
    """
    bad = failure(first)
    if bad:
        return bad
    r = ratio(first)
    if r > BAR:
        return "slower" if confirmed(r, ratio(again)) else "unconfirmed"
    return "faster" if r < 1.0 else "parity"


def worst(verdicts):
    """The verdict of a group of cells: the worst one; `missing` for an empty group."""
    return min(verdicts, key=ORDER.index, default="missing")


def shown(r, digits=2):
    """`r` with as few decimals as keep it on its side of 1.0 and of the bar (1.0504 is not printed as 1.05)."""
    text = f"{r:.{digits}f}"
    same_side = (float(text) > BAR) == (r > BAR) and (float(text) < 1.0) == (r < 1.0)
    return text if same_side or digits >= 9 else shown(r, digits + 1)
