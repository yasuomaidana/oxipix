"""`report.py <artifacts dir>`: one oxipix/OpenCV ratio table of every platform, as Markdown on stdout.

The directory holds one `gate-<platform>-<shard>` directory per job, each with `raw.jsonl` and `env.txt`.
Exits 1 when a platform of `PLATFORMS` (comma list) has no ratio at all.
"""
import json
import os
import re
import sys
from pathlib import Path

from verdict import BAR, confirmed, failure, ratio, shown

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


def against_base(sides):
    """oxipix head / oxipix base of both runs."""
    head, base = sides.get("head", [None, None]), sides.get("base", [None, None])
    return [h["ox_ms"] / b["ox_ms"] if h and b and "ox_ms" in h and "ox_ms" in b else None for h, b in zip(head, base)]


def flags_of(r, second, deltas):
    """`above` (above the bar, and the re-run does not contradict it), `once` (above the bar only in the first
    run) and `slower` (slower than the merge base, same rule)."""
    flags = {"above" if confirmed(r, second) else "once"} if r > BAR else set()
    return flags | ({"slower"} if confirmed(*deltas) else set())


def cell(sides):
    """The text of one table cell and its flags (see `flags_of`)."""
    first, again = sides.get("head", [None, None])
    # A parity mismatch keeps its ratio here and gets a mark below.
    state = failure(dict(first, parity=True)) if first else ""
    if state is not None:
        return state, set()
    r, second, deltas = ratio(first), ratio(again), against_base(sides)
    flags = flags_of(r, second, deltas)
    text = f"**{shown(r)}** ❗" if "above" in flags else shown(r)
    text += f" ({shown(second)})" if second is not None else ""
    if deltas[0] is not None:
        text += f" ×{deltas[0]:.2f}" + (" 🐢" if "slower" in flags else "")
    return text + ("" if first.get("parity", True) else " ≠"), flags


def table(found):
    """The head line, the line of every row, and the rows that carry each flag (`blank`: a column without a cell)."""
    columns = sorted({k[:2] for k in found})
    rows, flagged = {}, {"above": set(), "once": set(), "slower": set(), "blank": set()}
    for key, sides in found.items():
        column, row = key[:2], key[2:]
        text, flags = cell(sides)
        rows.setdefault(row, {})[column] = text
        for flag in flags:
            flagged[flag].add(row)
    flagged["blank"] = {row for row, by in rows.items() if any(not by.get(c) for c in columns)}
    head = "| kernel | size | mode | " + " | ".join(" ".join(c) for c in columns) + " |\n"
    head += "|---|---|---|" + "---:|" * len(columns) + "\n"
    line = {row: "| " + " | ".join(row) + " | " + " | ".join(by.get(c, "") for c in columns) + " |\n"
            for row, by in rows.items()}
    return head, line, flagged


def environment(env):
    return "".join(f"- **{p}**: {'; '.join(lines)}\n" for p, lines in sorted(env.items()))


def missing(found):
    """Expected platforms without a single ratio."""
    have = {k[0] for k, sides in found.items() if any(ratio(x) is not None for x in sides.get("head", [None]))}
    return sorted(set(filter(None, os.environ.get("PLATFORMS", "").split(","))) - have)


def render(found, env):
    head, line, flagged = table(found)
    text = (f"## oxipix / OpenCV\n\n{environment(env)}\n"
            f"Ratio of lower quartiles; `(x)` is the in-job re-run; **❗** above {BAR} and not at or below it in the "
            f"re-run; `×y` is ref / merge base (🐢 above {BAR}, same rule); ≠ parity mismatch (different work); "
            "n/a the ref lacks the API.\n\n"
            f"Rows with a cell above {BAR}: {len(flagged['above'])}. "
            f"Rows with a repeated slowdown: {len(flagged['slower'])}. "
            f"Rows with a cell above {BAR} only in the first run (not marked): {len(flagged['once'])}. "
            f"Rows with an empty cell (not measured on that column): {len(flagged['blank'])}.\n\n")
    body = "".join(line[row] for row in sorted(line))
    if len((text + body).encode()) > LIMIT:
        text += "The full table is too large for a summary: only flagged rows are shown (all rows: the artifacts).\n\n"
        body = "".join(line[row] for row in sorted(flagged["above"] | flagged["slower"]))
    return (text + head + body).encode()[:LIMIT].decode(errors="ignore")


def main():
    found, env = read(Path(sys.argv[1]))
    print(render(found, env))
    gone = missing(found)
    if gone:
        sys.exit(f"no OpenCV ratio from: {', '.join(gone)}")


if __name__ == "__main__":
    main()
