"""The tables of the READMEs, generated from the stored results of one `opencv-gate` run.

    table.py --collect <artifacts dir> --run <run id>   stores the run as RESULTS (one JSON object per line)
    table.py                                            rewrites the marked blocks of FILES from RESULTS
    table.py --check                                    exits 1 when a block differs from what RESULTS gives

A block is the text between `<!-- opencv-gate:<name>:begin -->` and `<!-- opencv-gate:<name>:end -->`; the names
are `summary` (one row per kernel) and `cells` (every cell). No number is typed by hand: ratios, verdicts and
counts all come from `verdict.py` and the unrounded times.
"""
import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cells
from verdict import BAR, WITHIN, ratio, shown, verdict, worst

REPO = Path(__file__).resolve().parents[2]
GATE = "docs/research/opencv-parity/results/gate"
RESULTS = REPO / GATE / "main.jsonl"
FILES = ["README.md", "crates/oxipix-imgproc/README.md", f"{GATE}/main.md"]
# (platform, variant) in the order of the table columns, with the name each is printed under.
COLUMNS = {("macos-arm64", "pool"): "macOS arm64, `apple-pool`", ("macos-arm64", "nopool"): "macOS arm64",
           ("linux-arm64", "parallel"): "Linux arm64", ("linux-x86_64", "parallel"): "Linux x86_64"}
THREADS = {"1T": "1 thread", "all": "all threads"}
MEASURED = ("ox_ms", "ocv_ms", "load_max", "rounds", "parity", "error")
MARKS = {"slower": "**{}**", "unconfirmed": "{} ?", "mismatch": "{} ≠"}
RUNS = "https://github.com/yasuomaidana/oxipix/actions/runs"


def environment(lines):
    """The fields of one job's `env.txt`."""
    opencv, rustc, system = lines[0].split("; ")
    env = dict(opencv=opencv.removeprefix("OpenCV "), rustc=rustc.removeprefix("rustc "), os=system)
    for line in lines[1:]:
        if line.startswith("ref "):
            env["ref"] = line.split()[1].rstrip(";")
        elif ": " in line:
            key, value = line.split(": ", 1)
            env[key] = value
    return env


def jobs(root):
    """(platform, environment, rows of the measured ref) of every job directory of a downloaded run."""
    for job in sorted(root.iterdir()):
        if (job / "raw.jsonl").exists() and (job / "env.txt").exists():
            rows = [json.loads(line) for line in (job / "raw.jsonl").read_text().splitlines()]
            head = [x for x in rows if x["build"].startswith("head-")]
            yield re.sub(r"^gate-|-\d+$", "", job.name), environment((job / "env.txt").read_text().splitlines()), head


def whole(platform, envs):
    """Stops when the jobs of a platform are not all the shards of one run (`i/n` for every i below n)."""
    shards = sorted(e["shard"] for e in envs if "shard" in e)
    count = int(shards[0].split("/")[1]) if shards else 0
    if shards != sorted(f"{i}/{count}" for i in range(count)):
        raise SystemExit(f"{platform}: shards {shards} are not the {count} shards of one run")


def platform_of(envs):
    """What the jobs of one platform ran on."""
    def several(key):
        return sorted({e[key] for e in envs if key in e})

    cpus = Counter(e["cpu"] for e in envs if "cpu" in e)
    return dict(opencv=several("opencv"), rustc=several("rustc"), os=several("os"), measured=several("measured"),
                cpu=[f"{name} ({n} of {len(envs)} jobs)" for name, n in sorted(cpus.items())], jobs=len(envs))


def gather(root, date):
    """The environments of every platform's jobs, and the rows of every cell as {"first": ..., "again": ...}."""
    by_platform, found = {}, {}
    for platform, env, rows in jobs(root):
        by_platform.setdefault(platform, []).append(dict(env, **({"measured": date} if date else {})))
        for x in rows:
            key = (platform, x["build"].split("-", 1)[1], x["kernel"], x["size"], x["mode"])
            found.setdefault(key, {})["again" if x.get("rerun") else "first"] = {k: x[k] for k in MEASURED if k in x}
    return by_platform, found


def one_ref(by_platform):
    """The commit every job measured. Stops when they do not agree."""
    refs = {e.get("ref") for envs in by_platform.values() for e in envs}
    if len(refs) != 1 or None in refs:
        raise SystemExit(f"the jobs do not measure one commit: {sorted(map(str, refs))}")
    return refs.pop()


def collect(root, run, date=None):
    """The lines of RESULTS: the description of the run, then one line per measured cell, sorted."""
    by_platform, found = gather(root, date)
    ref = one_ref(by_platform)
    for platform, envs in by_platform.items():
        whole(platform, envs)
    meta = dict(schema=1, run=run, ref=ref, platforms={p: platform_of(e) for p, e in by_platform.items()})
    names = ("platform", "variant", "kernel", "size", "mode")
    lines = [json.dumps(dict(zip(names, key), **found[key]), sort_keys=True) for key in sorted(found)]
    return [json.dumps(meta, sort_keys=True)] + lines


def load(path):
    """The description of the stored run, and (platform, variant, kernel, size, mode) -> (first row, re-run row)."""
    meta, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    found = {(x["platform"], x["variant"], x["kernel"], x["size"], x["mode"]): (x.get("first"), x.get("again"))
             for x in rows}
    return meta, found


def expected(columns):
    """Every cell a whole run measures on `columns`."""
    return {(p, v, k, s, m) for p, v in columns for k, s in cells.pairs() for m in cells.modes_for(k, s)}


def complete(found):
    """`found` with every expected cell of its columns; a cell without a row is (None, None), which reads `missing`."""
    columns = [c for c in COLUMNS if any(k[:2] == c for k in found)]
    return columns, {key: found.get(key, (None, None)) for key in expected(columns) | set(found)}


def threads(mode):
    """The column a mode is printed in: `one` is the one-thread run, every other mode uses all threads."""
    return "1T" if mode == "one" else "all"


def worst_ratio(runs):
    """The worst verdict of `runs` (a list of (first, again)) and the largest ratio among the cells that have it."""
    verdicts = [verdict(*run) for run in runs]
    state = worst(verdicts)
    ratios = [ratio(run[0]) for run, v in zip(runs, verdicts) if v == state]
    return state, max((r for r in ratios if r is not None), default=None)


def group_text(runs):
    """One cell of the kernel table: the worst ratio of `runs`, marked by its verdict, and how many of the cells
    have no row."""
    measured = [run for run in runs if run[0] is not None]
    absent = len(runs) - len(measured)
    state, r = worst_ratio(measured)
    text = MARKS.get(state, "{}").format(shown(r)) if r is not None else state * bool(measured)
    if not absent:
        return text
    return f"{text} ({absent} missing)" if text else f"{absent} missing"


def kernel_verdict(runs):
    """The `Speed (5 %)` text of a kernel from all its cells."""
    verdicts = [verdict(*run) for run in runs]
    state = worst(verdicts)
    return state if state in WITHIN + ("n/a",) else f"{state}: {verdicts.count(state)} of {len(verdicts)} cells"


def group(found, column, name):
    """The cells of one platform column and thread setting."""
    return [run for k, run in found.items() if k[:2] == column and threads(k[4]) == name]


def kernel_rows(columns, found):
    """The lines of the kernel table."""
    by_kernel = {}
    for key, run in found.items():
        by_kernel.setdefault(key[2], {})[key] = run
    for kernel, mine in sorted(by_kernel.items()):
        texts = [group_text(group(mine, c, name)) for c in columns for name in THREADS]
        sizes = len({k[3] for k in mine})
        yield f"| `{kernel}` | {sizes} | " + " | ".join(texts) + f" | {kernel_verdict(list(mine.values()))} |\n"


def within(runs):
    """`n of m`: how many of `runs` are within the bar."""
    return f"{sum(verdict(*run) in WITHIN for run in runs)} of {len(runs)}"


def count_rows(columns, found):
    """One line per column: how many of its cells are within the bar, per thread setting, and the other verdicts."""
    for column in columns:
        others = Counter(verdict(*run) for k, run in found.items() if k[:2] == column)
        rest = [f"{n} {v}" for v, n in sorted(others.items()) if v not in WITHIN + ("slower", "unconfirmed")]
        yield (f"| {COLUMNS[column]} | {within(group(found, column, '1T'))} | {within(group(found, column, 'all'))} | "
               f"{others['slower']} | {others['unconfirmed']} | {', '.join(rest) or '0'} |\n")


def kernel_counts(found):
    """The sentence that counts kernels by the worst verdict of their cells."""
    by_kernel = {}
    for key, run in found.items():
        by_kernel.setdefault(key[2], []).append(verdict(*run))
    states = Counter(worst(v) for v in by_kernel.values())
    within = sum(states[v] for v in WITHIN)
    rest = "; ".join(f"{n} {v}" for v, n in sorted(states.items()) if v not in WITHIN + ("slower",))
    return (f"Of {len(by_kernel)} kernels, **{within}** are within {BAR} of OpenCV's time or faster in every cell on "
            f"every platform ({states['faster']} of them faster in every cell), and **{states['slower']}** have at "
            f"least one cell above {BAR}" + (f". Other kernels: {rest}" if rest else "") + ".")


def highest_load(found, platform):
    """The highest 1-minute load average that a cell of `platform` saw during its rounds."""
    loads = [row["load_max"] for key, run in found.items() if key[0] == platform for row in run
             if row and "load_max" in row]
    return f"{max(loads):.1f}" if loads else "not recorded"


def caption(meta, found):
    """Where the numbers come from: run, commit, and per platform the processor, OpenCV, compiler, day and load."""
    lines = [f"Measured by [`opencv-gate` run {meta['run']}]({RUNS}/{meta['run']}) on GitHub-hosted runners, oxipix "
             f"at commit `{meta['ref'][:7]}`. Generated by `comparisons/opencv-gate/table.py` from `{GATE}/main.jsonl`"
             "; do not edit by hand.\n\n"]
    for platform, p in sorted(meta["platforms"].items()):
        cpu = "; ".join(p["cpu"]) or "processor not recorded"
        lines.append(f"- **{platform}**: {cpu}; OpenCV {', '.join(p['opencv'])}; rustc {', '.join(p['rustc'])}; "
                     f"measured {', '.join(p['measured']) or 'date not recorded'}; {p['jobs']} jobs; highest load "
                     f"average {highest_load(found, platform)}.\n")
    return "".join(lines)


def summary(meta, found):
    """The `summary` block: caption, counts and one row per kernel."""
    columns, found = complete(found)
    names = [f"{COLUMNS[c]}: {t}" for c in columns for t in THREADS]
    return (caption(meta, found) + "\n" + kernel_counts(found) + "\n\n"
            + f"| Platform | 1 thread: cells within {BAR} | All threads: cells within {BAR} | Above {BAR} | "
            + "Unconfirmed | Other |\n|---|---:|---:|---:|---:|---|\n" + "".join(count_rows(columns, found)) + "\n"
            + "| Kernel | Sizes | " + " | ".join(names) + " | Speed (5 %) |\n"
            + "|---|---:|" + "---:|" * len(names) + "---|\n" + "".join(kernel_rows(columns, found)))


def cell_text(first, again):
    """One cell of the full table: `oxipix ms / OpenCV ms (ratio)`, with the re-run's ratio after it."""
    state = verdict(first, again)
    if ratio(first) is None:
        return state
    text = f"{first['ox_ms']:.3f} / {first['ocv_ms']:.3f} ({shown(ratio(first))})"
    text = f"**{text}**" if state == "slower" else text
    text += f", re-run {shown(ratio(again))}" if ratio(again) is not None else ""
    return text + (" ≠" if state == "mismatch" else "")


def every_cell(meta, found):
    """The `cells` block: one row per kernel, size and mode."""
    columns, found = complete(found)
    head = ("| Kernel | Size | Mode | " + " | ".join(COLUMNS[c] for c in columns) + " |\n"
            + "|---|---|---|" + "---:|" * len(columns) + "\n")
    rows = sorted({k[2:] for k in found})
    body = [f"| `{row[0]}` | {row[1]} | {row[2]} | "
            + " | ".join(cell_text(*found[c + row]) if c + row in found else "" for c in columns) + " |\n"
            for row in rows]
    return caption(meta, found) + "\n" + head + "".join(body)


def blocks(path):
    meta, found = load(path)
    return {"summary": summary(meta, found), "cells": every_cell(meta, found)}


def replaced(text, name, body):
    """`text` with the block `name` set to `body`; None when `text` has no such block."""
    begin, end = f"<!-- opencv-gate:{name}:begin -->", f"<!-- opencv-gate:{name}:end -->"
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
        if begin in text or end in text:
            raise SystemExit(f"the markers of the block `{name}` are not one ordered pair")
        return None
    return text[:text.index(begin) + len(begin)] + "\n" + body + text[text.index(end):]


def generated(text, rendered):
    """`text` with every block it has regenerated. Stops on a text without any block."""
    seen = False
    for name, body in rendered.items():
        new = replaced(text, name, body)
        seen, text = seen or new is not None, text if new is None else new
    if not seen:
        raise SystemExit("no opencv-gate block in the file")
    return text


def stale(path, rendered):
    """The diff from the file to what the stored results give; empty when the file is up to date."""
    old = path.read_text()
    new = generated(old, rendered)
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), str(path), "generated", n=1)), new


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, default=[REPO / f for f in FILES])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 when a block is out of date")
    ap.add_argument("--collect", type=Path, help="the downloaded artifacts of one run, to store as --results")
    ap.add_argument("--run", help="the id of the collected run")
    ap.add_argument("--date", help="the day of a run whose env.txt has no `measured` line")
    return ap.parse_args(argv)


def main(argv=None):
    a = arguments(argv)
    if a.collect:
        if not a.run:
            raise SystemExit("--collect needs --run")
        a.results.write_text("\n".join(collect(a.collect, a.run, a.date)) + "\n")
        return 0
    rendered, failed = blocks(a.results), 0
    for path in a.files:
        diff, new = stale(path, rendered)
        if diff and a.check:
            failed = 1
            sys.stderr.write(f"{path}: differs from {a.results}; run table.py\n{diff}")
        elif diff:
            path.write_text(new)
    return failed


if __name__ == "__main__":
    sys.exit(main())
