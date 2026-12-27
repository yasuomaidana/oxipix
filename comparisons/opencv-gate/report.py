"""`report.py <artifacts dir>`: one oxipix/OpenCV ratio table of every platform, as Markdown on stdout.

The directory holds one `gate-<platform>-<shard>` directory per job, each with `raw.jsonl` and `env.txt`.
Exits 1 when a platform of `PLATFORMS` (comma list) has no ratio at all.
"""
import json
import os
import re
import sys
from pathlib import Path

import cells

BAR = 1.05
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


def ratios(runs):
    """The ratios to OpenCV of the first run and of the re-run."""
    return [x.get("r") if x else None for x in runs]


def repeats(values):
    return all(v is not None and v > BAR for v in values)


def against_base(sides):
    """oxipix head / oxipix base of both runs."""
    head, base = sides.get("head", [None, None]), sides.get("base", [None, None])
    return [h["ox_ms"] / b["ox_ms"] if h and b and "ox_ms" in h and "ox_ms" in b else None for h, b in zip(head, base)]


def error(message):
    """The text for a side without a result. Only an error of oxipix itself is a loss."""
    if "unavailable" in message:
        return "n/a"
    return "OpenCV error" if message.startswith("OpenCV:") else "**error** ❗"


def named(kernel):
    return f"{kernel} ≈" if cells.is_nearest(kernel) else kernel


def cell(sides):
    """The text of one table cell, and whether it is lost (above the bar twice, or oxipix returns an error), and
    whether it is a repeated slowdown."""
    first, again = sides.get("head", [None, None])
    if first is None:
        return "", False, False
    if "error" in first:
        text = error(first["error"])
        return text, "❗" in text, False
    above, slower = repeats(ratios([first, again])), repeats(against_base(sides))
    text = f"**{first['r']:.2f}** ❗" if above else f"{first['r']:.2f}"
    if again and again.get("r") is not None:
        text += f" ({again['r']:.2f})"
    delta = against_base(sides)[0]
    if delta is not None:
        text += f" ×{delta:.2f}" + (" 🐢" if slower else "")
    if not first["parity"]:
        text += " ≠"
    return text, above, slower


def table(found):
    columns = sorted({k[:2] for k in found})
    rows, marked, slowed = {}, set(), set()
    for key, sides in found.items():
        column, row = key[:2], key[2:]
        text, above, slower = cell(sides)
        rows.setdefault(row, {})[column] = text
        if above:
            marked.add(row)
        if slower:
            slowed.add(row)
    head = "| kernel | size | mode | " + " | ".join(" ".join(c) for c in columns) + " |\n"
    head += "|---|---|---|" + "---:|" * len(columns) + "\n"
    line = {row: "| " + " | ".join((named(row[0]), *row[1:])) + " | " + " | ".join(by.get(c, "") for c in columns) + " |\n"
            for row, by in rows.items()}
    return head, line, marked | slowed, len(marked), len(slowed)


def environment(env):
    return "".join(f"- **{p}**: {'; '.join(lines)}\n" for p, lines in sorted(env.items()))


def missing(found):
    """Expected platforms without a single ratio."""
    have = {k[0] for k, sides in found.items() if any(x is not None for x in ratios(sides.get("head", [None])))}
    return sorted(set(filter(None, os.environ.get("PLATFORMS", "").split(","))) - have)


def accuracy(root):
    """The output comparison of every platform and variant as a table; empty without one."""
    rows, columns = {}, set()
    for job in sorted(root.glob("gate-*/accuracy.jsonl")):
        platform = re.sub(r"^gate-|-\d+$", "", job.parent.name)
        for x in map(json.loads, job.read_text().splitlines()):
            column = f"{platform} {x['build'].split('-', 1)[1]}"
            columns.add(column)
            rows.setdefault((x["kernel"], x["size"]), {})[column] = x
    if not rows:
        return ""
    columns = sorted(columns)
    lost = sum(any("❗" in difference(x) for x in by.values()) for by in rows.values())
    text = ("\n## Output difference\n\nWhole outputs, without timing; **❗** over the limit or an error of oxipix; "
            "≈ against the nearest pipeline of OpenCV calls, not the same function; in brackets, what the limit does "
            f"not cover.\n\nRows with a miss: {lost} of {len(rows)}.\n\n"
            "| kernel | size | limit | " + " | ".join(columns) + " |\n|---|---|---|" + "---:|" * len(columns) + "\n")
    for (kernel, size), by in sorted(rows.items()):
        rule = next(iter(by.values()))["rule"]
        found = " | ".join(difference(by[c]) if c in by else "" for c in columns)
        text += f"| {named(kernel)} | {size} | {rule} | {found} |\n"
    return text


def difference(x):
    if "value" not in x:
        return error(x.get("failed") or x["error"])
    text = f"{x['value']:.3g}" if x["ok"] else f"**{x['value']:.3g}** ❗"
    return text + (f" ({x['note']})" if x["note"] else "")


def render(found, env):
    head, line, flagged, above, slower = table(found)
    text = (f"## oxipix / OpenCV\n\n{environment(env)}\n"
            f"Ratio of lower quartiles; `(x)` is the in-job re-run; **❗** lost: above {BAR} in both runs, or oxipix "
            "returns an error; ≈ against the nearest pipeline of OpenCV calls, not the same function; "
            f"`×y` is ref / merge base (🐢 above {BAR} in both runs); ≠ parity mismatch (different work); "
            "n/a the ref lacks the API.\n\n"
            f"Rows with a lost cell: {above}. Rows with a repeated slowdown: {slower}.\n\n")
    body = "".join(line[row] for row in sorted(line))
    if len((text + body).encode()) > LIMIT:
        text += "The full table is too large for a summary: only flagged rows are shown (all rows: the artifacts).\n\n"
        body = "".join(line[row] for row in sorted(flagged))
    return (text + head + body).encode()[:LIMIT].decode(errors="ignore")


def main():
    found, env = read(Path(sys.argv[1]))
    print(render(found, env))
    print(accuracy(Path(sys.argv[1])))
    gone = missing(found)
    if gone:
        sys.exit(f"no OpenCV ratio from: {', '.join(gone)}")


if __name__ == "__main__":
    main()
