"""Counts what passed, missed, failed or was not measured, against what the request should have measured."""
from collections import Counter

import accuracy
import cells
import request

BAR = 1.05
PASS, UNCONFIRMED, MISS, ERROR, UNMEASURED = "pass", "unconfirmed", "miss", "error", "not measured"
STATES = [PASS, UNCONFIRMED, MISS, ERROR, UNMEASURED]
# The names of one reason that are listed before "and n more".
NAMES = 60
LACKS = "the ref lacks the API"


def failure(message):
    """(state, reason) of a side that gave no result. Only an error of oxipix itself is a loss."""
    if "unavailable at this ref" in message:
        return UNMEASURED, LACKS
    if message.startswith("OpenCV:"):
        return UNMEASURED, "OpenCV failed"
    return ERROR, "oxipix returned an error"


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


def shown(r, digits=2):
    """`r` with as few decimals as keep it on its side of 1.0 and of the bar (1.0504 is not printed as 1.05)."""
    text = f"{r:.{digits}f}"
    same_side = (float(text) > BAR) == (r > BAR) and (float(text) < 1.0) == (r < 1.0)
    return text if same_side or digits >= 9 else shown(r, digits + 1)


def slow(runs):
    """Whether the cell of these two rows is above the bar and confirmed."""
    first, again = map(ratio, runs)
    return confirmed(first, again)


def time_state(runs):
    """(state, reason) of the first run and the re-run of one cell."""
    first = runs[0]
    if first is None:
        return UNMEASURED, "no result"
    if "error" in first:
        return failure(first["error"])
    if ratio(first) is None:
        return UNMEASURED, "no ratio"
    # Before the time: a ratio of different work is not a speed verdict, whichever side it favours.
    if not first["parity"]:
        return UNMEASURED, "the two sides did different work"
    if slow(runs):
        return MISS, "slower than the bar"
    if ratio(first) > BAR:
        # Neither a pass nor a miss: taking the better of two readings is biased towards passing.
        return UNCONFIRMED, "above the bar once, at or below it when measured again"
    return PASS, ""


def output_state(row):
    if row is None:
        return UNMEASURED, "no output comparison"
    if row["rule"] != accuracy.RULE_OF[row["kernel"]].text:
        return UNMEASURED, "output judged by an older rule"
    if tuple(row.get("modes", ())) != cells.MODES:
        return UNMEASURED, "output not compared in every threading mode"
    if "failed" in row:
        return failure(row["failed"])
    if not row["ok"]:
        return MISS, "output over the limit"
    if row.get("mute"):
        return UNMEASURED, "the ref refuses overlapping pages of text too"
    return PASS, ""


def worst(states):
    return min(states, key=lambda s: [ERROR, MISS, UNMEASURED, UNCONFIRMED, PASS].index(s[0]))


def why_absent(platform, kernel, size):
    """Why the gate leaves a cell out on purpose, or an empty text."""
    if not cells.is_timed(kernel, size):
        return "compared but not timed on purpose"
    return cells.SKIPPED.get((platform, f"{kernel} {size}"), "")


def expected(columns, only):
    """(platform, variant, kernel, size) of everything the request should have compared or timed."""
    return [(*column, *pair) for column in columns for pair in cells.pairs(only)]


def timed(found, pair):
    """{key: (state, reason)} of the modes of one cell."""
    platform, _, kernel, size = pair
    absent = why_absent(platform, kernel, size)
    keys = [(*pair, mode) for mode in cells.modes_for(kernel, size)]
    runs = [found.get(key, {}).get("head", [None, None]) for key in keys]
    return {key: (UNMEASURED, absent) if absent else time_state(r) for key, r in zip(keys, runs)}


def judge(found, outputs, columns, only):
    """{"time" | "output" | "both": {key: (state, reason)}} for every cell the request should have measured. Keys are
    those of `found`, or of `outputs` for "output"."""
    pairs = expected(columns, only)
    output = {pair: output_state(outputs.get(pair)) for pair in pairs if pair[2] in accuracy.RULE_OF}
    time = {key: state for pair in pairs for key, state in timed(found, pair).items()}
    both = {key: worst([state, output.get(key[:4], (PASS, ""))]) for key, state in time.items()}
    return {"time": time, "output": output, "both": both}


def counts(states):
    """Table lines: how many cells of each kind are in which state."""
    names = {"time": "time", "output": "output", "both": "time and output"}
    text = "| | OpenCV side | expected | " + " | ".join(STATES) + " |\n|---|---|" + "---:|" * (len(STATES) + 1) + "\n"
    for kind, by in states.items():
        for nearest, side in ((False, "same function"), (True, "nearest pipeline ≈")):
            tally = Counter(state for key, (state, _) in by.items() if cells.is_nearest(key[2]) == nearest)
            numbers = [sum(tally.values()), *(tally[s] for s in STATES)]
            text += f"| {names[kind]} | {side} | " + " | ".join(map(str, numbers)) + " |\n"
    return text


def split_line(states, split):
    """How many outputs were compared with OpenCV's answer of all threads in every mode."""
    marked = [key for key in states["output"] if key in split]
    names = ", ".join(" ".join(key) for key in marked[:NAMES])
    return f"\n{accuracy.SPLIT} (‡): {len(marked)} of the output cells{': ' if names else ''}{names}\n"


def unmeasured(states):
    """One line per reason and column with the cells that were not measured."""
    groups = {}
    for kind in ("time", "output"):
        for key, (state, reason) in states[kind].items():
            if state == UNMEASURED:
                groups.setdefault((kind, reason, " ".join(key[:2])), {})[" ".join(key[2:4])] = None
    text = ""
    for (kind, reason, column), names in sorted(groups.items()):
        rest = f" and {len(names) - NAMES} more" if len(names) > NAMES else ""
        text += f"- {kind}, {column}, {reason}: {', '.join(list(names)[:NAMES])}{rest}\n"
    return text


def missing_shards(root, platforms, only):
    """The jobs of the request without a result file."""
    jobs = (f"gate-{m['platform']}-{m['shard']}" for m in request.matrix(len(cells.timed_pairs(only)))
            if m["platform"] in platforms)
    return [job for job in jobs if not (root / job / "raw.jsonl").exists()]


def render(states, shards, split=()):
    text = "## Totals\n\nCells are kernel, size, build and, for times, mode. A cell counts as time and output only if "
    text += "both pass; a kernel without an output rule counts by its time alone.\n\n"
    text += (f"A time above {BAR} is measured a second time. It is a miss unless that one is at most {BAR}; then it is "
             "unconfirmed, which is neither a pass nor a miss. A time of at most "
             f"{BAR} passes at once and gets no second look, so the totals lean towards a pass.\n\n")
    text += counts(states) + split_line(states, split)
    if shards:
        text += f"\n**Jobs without a result: {', '.join(shards)}**\n"
    gone = unmeasured(states)
    return text + (f"\nNot measured:\n\n{gone}" if gone else "")
