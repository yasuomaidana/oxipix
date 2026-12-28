"""`report.py <artifacts dir>`: one oxipix/OpenCV ratio table of every platform, as Markdown on stdout.

The directory holds one `gate-<platform>-<shard>` directory per job, each with `raw.jsonl` and `env.txt`.
`KERNELS` is the kernel list of the request and `PLATFORMS` (comma list) its platforms: what they ask for and the
directory lacks counts as not measured. Exits 1 when a platform of `PLATFORMS` has no ratio at all.
"""
import json
import os
import re
import sys
from pathlib import Path

import accuracy
import cells
import tally
from tally import BAR

# Under the 1 MiB limit of a job summary.
LIMIT = 900_000


def read(root):
    """(platform, variant, kernel, size, mode) -> {side: [first row, re-run row]}, and the environment lines."""
    found, env = {}, {}
    for job in sorted(root.iterdir()):
        platform = re.sub(r"^gate-|-\d+$", "", job.name)
        if (job / "env.txt").exists():
            env.setdefault(platform, (job / "env.txt").read_text().splitlines())
        raw = job / "raw.jsonl"
        for line in raw.read_text().splitlines() if raw.exists() else []:
            x = json.loads(line)
            side, variant = x["build"].split("-", 1)
            key = (platform, variant, x["kernel"], x["size"], x["mode"])
            found.setdefault(key, {}).setdefault(side, [None, None])[1 if x.get("rerun") else 0] = x
    return found, env


def repeats(values):
    return all(v is not None and v > BAR for v in values)


def against_base(sides):
    """oxipix head / oxipix base of both runs."""
    head, base = sides.get("head", [None, None]), sides.get("base", [None, None])
    return [h["ox_ms"] / b["ox_ms"] if h and b and "ox_ms" in h and "ox_ms" in b else None for h, b in zip(head, base)]


def error(message):
    """The text for a side without a result. Only an error of oxipix itself is a loss."""
    state, reason = tally.failure(message)
    if state == tally.ERROR:
        return "**error** ❗"
    return "n/a" if reason == tally.LACKS else "OpenCV error"


def named(kernel):
    return f"{kernel} ≈" if cells.is_nearest(kernel) else kernel


def second(again):
    """The text of a re-run."""
    if again is None:
        return " (no second run)"
    r = tally.ratio(again)
    return f" ({tally.shown(r)})" if r is not None else " (second run failed)"


def timed(runs, above):
    """The ratio of a cell with its re-run; `?` marks an unconfirmed one."""
    first, again = runs
    r = tally.ratio(first)
    text = f"**{tally.shown(r)}** ❗" if above else tally.shown(r)
    if above or again:
        text += second(again)
    return text + (" ?" if r > BAR and not above else "")


def cell(sides):
    """The text of one table cell, and whether it is lost (above the bar without a second run at or below it, or
    oxipix returns an error), and whether it is a repeated slowdown."""
    first, _ = runs = sides.get("head", [None, None])
    if first is None:
        return "", False, False
    if "error" in first:
        text = error(first["error"])
        return text, "❗" in text, False
    if tally.ratio(first) is None:
        # OpenCV's time is 0: there is no ratio to print.
        return "no ratio", False, False
    above, slower = tally.slow(runs), repeats(against_base(sides))
    text = timed(runs, above)
    delta = against_base(sides)[0]
    if delta is not None:
        text += f" ×{delta:.2f}" + (" 🐢" if slower else "")
    return text + ("" if first["parity"] else " ≠"), above, slower


def splits(outputs):
    """The outputs for which OpenCV has no single answer."""
    return {key for key, row in outputs.items() if row.get("split")}


def output_mark(states, pair, split):
    """What the output comparison says about a timed cell."""
    state = states["output"].get(pair, (tally.PASS,))[0]
    return {tally.PASS: "", tally.UNMEASURED: " out?"}.get(state, " **out** ❗") + (" ‡" if pair in split else "")


def table(found, states, split):
    columns = sorted({k[:2] for k in found})
    rows, marked, slowed, unsure = {}, set(), set(), set()
    for key, sides in found.items():
        column, row = key[:2], key[2:]
        text, above, slower = cell(sides)
        mark = output_mark(states, key[:4], split)
        rows.setdefault(row, {})[column] = text + mark
        if above or "❗" in mark:
            marked.add(row)
        if slower:
            slowed.add(row)
        if states["time"].get(key, ("",))[0] == tally.UNCONFIRMED:
            unsure.add(row)
    head = "| kernel | size | mode | " + " | ".join(" ".join(c) for c in columns) + " |\n"
    head += "|---|---|---|" + "---:|" * len(columns) + "\n"
    line = {row: "| " + " | ".join((named(row[0]), *row[1:])) + " | " + " | ".join(by.get(c, "") for c in columns) + " |\n"
            for row, by in rows.items()}
    return head, line, marked | slowed, (len(marked), len(slowed), len(unsure))


def environment(env):
    return "".join(f"- **{p}**: {'; '.join(lines)}\n" for p, lines in sorted(env.items()))


def missing(found):
    """Expected platforms without a single ratio."""
    have = {k[0] for k, sides in found.items() if tally.ratio(sides.get("head", [None])[0]) is not None}
    return sorted(set(platforms()) - have)


def platforms():
    """The platforms the request should have measured, from the comma list `PLATFORMS`."""
    return [p for p in os.environ.get("PLATFORMS", "").split(",") if p]


def read_outputs(root):
    """(platform, variant, kernel, size) -> row of the output comparison."""
    rows = {}
    for job in sorted(root.glob("gate-*/accuracy.jsonl")):
        platform = re.sub(r"^gate-|-\d+$", "", job.parent.name)
        for x in map(json.loads, job.read_text().splitlines()):
            rows[(platform, x["build"].split("-", 1)[1], x["kernel"], x["size"])] = x
    return rows


def output_table(outputs):
    """The output comparison of every platform and variant; empty without one."""
    if not outputs:
        return ""
    columns = sorted({key[:2] for key in outputs})
    text = ("\n## Output difference\n\nWhole outputs, without timing; **❗** over the limit or an error of oxipix; "
            "≈ against the nearest pipeline of OpenCV calls, not the same function; in brackets, further measured "
            "numbers.\n\n"
            "| kernel | size | limit | " + " | ".join(map(" ".join, columns)) + " |\n|---|---|---|" + "---:|" * len(columns)
            + "\n")
    for kernel, size in sorted({key[2:] for key in outputs}):
        by = [outputs.get((*column, kernel, size)) for column in columns]
        rule = next(x["rule"] for x in by if x)
        text += f"| {named(kernel)} | {size} | {rule} | {' | '.join(difference(x) if x else '' for x in by)} |\n"
    return text


def difference(x):
    if "value" not in x:
        text = error(x.get("failed") or x["error"])
    else:
        text = f"{x['value']:.3g}" if x["ok"] else f"**{x['field']} {x['value']:.3g}** ❗"
    return text + (f" ({x['note']})" if x.get("note") else "")


def render(found, env, states, split):
    head, line, flagged, (above, slower, unsure) = table(found, states, split)
    text = (f"## oxipix / OpenCV\n\n{environment(env)}\n"
            f"Ratio of lower quartiles; `(x)` is the in-job re-run; **❗** lost: above {BAR} without a "
            f"second run at or below it, or oxipix returns an error; `?` unconfirmed: above {BAR} and at or below it in "
            "the re-run; **out** ❗ the output misses its limit, `out?` it was not "
            "compared; ≈ against the nearest pipeline of OpenCV calls, not the same function; "
            f"`×y` is ref / merge base (🐢 above {BAR} in both runs); ≠ parity mismatch (different work); "
            f"n/a the ref lacks the API; ‡ {accuracy.SPLIT}.\n\n"
            f"Rows with a lost cell or output: {above}. Rows with a repeated slowdown: {slower}. "
            f"Rows with an unconfirmed cell (not marked as lost): {unsure}.\n\n")
    body = "".join(line[row] for row in sorted(line))
    if len((text + body).encode()) > LIMIT:
        text += "The full table is too large for a summary: only flagged rows are shown (all rows: the artifacts).\n\n"
        body = "".join(line[row] for row in sorted(flagged))
    return (text + head + body).encode()[:LIMIT].decode(errors="ignore")


def main():
    root = Path(sys.argv[1])
    found, env = read(root)
    outputs = read_outputs(root)
    seen = {key[:2] for key in [*found, *outputs]}
    columns = sorted(seen | {(p, v) for p in platforms() for v in cells.VARIANTS.get(p, ())})
    only = os.environ.get("KERNELS", "")
    states = tally.judge(found, outputs, columns, only)
    print(tally.render(states, tally.missing_shards(root, platforms(), only), splits(outputs)))
    print(render(found, env, states, splits(outputs)))
    print(output_table(outputs))
    gone = missing(found)
    if gone:
        sys.exit(f"no OpenCV ratio from: {', '.join(gone)}")


if __name__ == "__main__":
    main()
