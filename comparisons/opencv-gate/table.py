"""The tables of the READMEs, generated from the stored results of one `opencv-gate` run.

    table.py --collect <artifacts dir> --run <run id>   stores the run as RESULTS (one JSON object per line)
    table.py                                            rewrites the marked blocks of FILES from RESULTS
    table.py --check                                    exits 1 when a block differs from what RESULTS gives
    table.py --compare <table.md of the run>            exits 1 when RESULTS and the run's own report disagree

A block is the text between `<!-- opencv-gate:<name>:begin -->` and `<!-- opencv-gate:<name>:end -->`. The names are
`summary` (one row per kernel), `imgproc`, `mosaic` and `vectorize` (the kernels of one crate) and `cells` (every
cell). A kernel added to `cells.py` after the stored run is in no block; `table.py` names it on its output. No number
is typed by hand, and no state is decided here: ratios, printed numbers and the states pass, unconfirmed, miss, error
and not measured come from `tally.py`, which also judges the report of a run.
"""
import argparse
import copy
import difflib
import json
import re
import subprocess
import sys
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path

import cells
import report
import tally
from tally import BAR, ERROR, MISS, PASS, UNCONFIRMED, UNMEASURED

REPO = Path(__file__).resolve().parents[2]
GATE = "docs/research/opencv-parity/results/gate"
RESULTS = REPO / GATE / "main.jsonl"
FILES = ["README.md", "crates/oxipix-imgproc/README.md", "crates/oxipix-mosaic/README.md", f"{GATE}/main.md"]
PLATFORMS = {"macos-arm64": "macOS arm64", "linux-arm64": "Linux arm64", "linux-x86_64": "Linux x86_64"}
# (platform, variant) in the order of the table columns, with the name each is printed under. `apple-pool` is a
# default feature, so `pool` is the build a user gets.
COLUMNS = {("macos-arm64", "pool"): "macOS arm64", ("macos-arm64", "nopool"): "macOS arm64, no `apple-pool`",
           ("linux-arm64", "parallel"): "Linux arm64", ("linux-x86_64", "parallel"): "Linux x86_64"}
THREADS = {"1T": "1 thread", "all": "all threads"}
# The crate a kernel belongs to when it is not oxipix-imgproc.
CRATES = {"mosaic": ("page_crop", "page_unwarp", "page_dewarp", "page_planes", "page_overlap", "page_drift",
                     "page_stitch_*", "page_panorama*"),
          "vectorize": ("page_otsu_vectorize", "page_vectorize")}
MEASURED = ("ox_ms", "ocv_ms", "load_max", "rounds", "parity", "error")
COMPARED = ("rule", "modes", "ok", "field", "value", "limit", "note", "failed", "error", "mute", "split")
# The states that have a ratio to print, from the worst, with how the ratio is marked.
RATED = {MISS: "**{}**", UNCONFIRMED: "{} ?", PASS: "{}"}
DIFFERENT = "the two sides did different work"
# What a cell without a verdict is called in a table.
SHORT = {tally.LACKS: "n/a", "no result": "missing", "OpenCV failed": "OpenCV error", "no ratio": "no ratio",
         DIFFERENT: "≠", "oxipix returned an error": "**error**"}
RUNS = "https://github.com/yasuomaidana/oxipix/actions/runs"


def environment(lines):
    """The fields of one job's `env.txt`."""
    opencv, rustc, system = lines[0].split("; ")
    env = dict(opencv=opencv.removeprefix("OpenCV "), rustc=rustc.removeprefix("rustc "), os=system, left_out=[])
    for line in lines[1:]:
        if line.startswith("ref "):
            env["ref"] = line.split()[1].rstrip(";")
        elif re.match(r"head-\S+: no '", line):
            env["left_out"].append(line)
        elif ": " in line:
            key, value = line.split(": ", 1)
            env[key] = value
    return env


def lines_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def jobs(root):
    """(platform, environment, rows of the measured ref, rows of its output comparison) of every job directory."""
    for job in sorted(root.iterdir()):
        if (job / "raw.jsonl").exists() and (job / "env.txt").exists():
            head = [x for x in lines_of(job / "raw.jsonl") if x["build"].startswith("head-")]
            env = environment((job / "env.txt").read_text().splitlines())
            yield re.sub(r"^gate-|-\d+$", "", job.name), env, head, lines_of(job / "accuracy.jsonl")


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
    before = [float(e["load before measuring"]) for e in envs if "load before measuring" in e]
    return dict(opencv=several("opencv"), rustc=several("rustc"), os=several("os"), measured=several("measured"),
                cpu=[f"{name} ({n} of {len(envs)} jobs)" for name, n in sorted(cpus.items())], jobs=len(envs),
                load_before=[min(before), max(before)] if before else [],
                left_out=sorted({line for e in envs for line in e["left_out"]}))


def gather(root, date):
    """The environments of every platform's jobs, the rows of every cell as {"first": ..., "again": ...}, and the
    row of every output comparison."""
    by_platform, found, outputs = {}, {}, {}
    for platform, env, rows, compared in jobs(root):
        by_platform.setdefault(platform, []).append(dict(env, **({"measured": date} if date else {})))
        for x in rows:
            key = (platform, x["build"].split("-", 1)[1], x["kernel"], x["size"], x["mode"])
            found.setdefault(key, {})["again" if x.get("rerun") else "first"] = {k: x[k] for k in MEASURED if k in x}
        for x in compared:
            key = (platform, x["build"].split("-", 1)[1], x["kernel"], x["size"])
            outputs[key] = {k: x[k] for k in COMPARED if k in x}
    return by_platform, found, outputs


def one_ref(by_platform, commit=None):
    """The commit every job measured. Stops when they do not agree, when it is not `commit` (if given), or when a
    platform has no job."""
    absent = sorted(set(PLATFORMS) - set(by_platform))
    if absent:
        raise SystemExit(f"no job of: {', '.join(absent)}")
    refs = {e.get("ref") for envs in by_platform.values() for e in envs}
    if len(refs) != 1 or None in refs:
        raise SystemExit(f"the jobs do not measure one commit: {sorted(map(str, refs))}")
    if commit and refs != {commit}:
        raise SystemExit(f"the jobs measure {refs.pop()}, not {commit}")
    return refs.pop()


def listed_at(ref):
    """The kernels that `cells.py` lists at the commit `ref`. The checkout can be newer than the measured commit."""
    path = "comparisons/opencv-gate/cells.py"
    source = subprocess.run(["git", "-C", str(REPO), "show", "--end-of-options", f"{ref}:{path}"],
                            capture_output=True, text=True)
    if source.returncode:
        raise SystemExit(f"cannot read {path} at the measured commit; if it is not in this clone, run "
                         f"`git fetch origin {ref}`\n{source.stderr}")
    names = {}
    exec(source.stdout, names)
    return sorted({kernel for kernel, _ in names["pairs"]()})


def collect(root, run, date=None, kernels="", commit=None):
    """The lines of RESULTS: the description of the run, then one line per measured cell and per compared output,
    sorted. `kernels` is the kernel list of the request; empty for a whole run. `listed_kernels` in the description
    is every kernel that the gate had at the measured commit."""
    by_platform, found, outputs = gather(root, date)
    ref = one_ref(by_platform, commit)
    for platform, envs in by_platform.items():
        whole(platform, envs)
    meta = dict(schema=2, run=run, ref=ref, kernels=kernels, listed_kernels=listed_at(ref),
                platforms={p: platform_of(e) for p, e in by_platform.items()})
    names = ("platform", "variant", "kernel", "size", "mode")
    lines = [json.dumps(dict(zip(names, key), **found[key]), sort_keys=True) for key in sorted(found)]
    lines += [json.dumps(dict(zip(names, key), output=outputs[key]), sort_keys=True) for key in sorted(outputs)]
    return [json.dumps(meta, sort_keys=True)] + lines


def added_later(meta):
    """The kernels of the request that `cells.py` lists now and did not at the measured commit; none for a file
    without the list, which judges every kernel."""
    listed = meta.get("listed_kernels")
    return [] if listed is None else sorted({k for k, _ in cells.pairs(meta.get("kernels", ""))} - set(listed))


def by_cell(rows):
    """The stored rows by their keys: the times of every cell and every output comparison."""
    found = {(x["platform"], x["variant"], x["kernel"], x["size"], x["mode"]): {
        "head": [x.get("first"), x.get("again")]} for x in rows if "mode" in x}
    outputs = {(x["platform"], x["variant"], x["kernel"], x["size"]): dict(x["output"], kernel=x["kernel"])
               for x in rows if "output" in x}
    return found, outputs


def without(states, kernels):
    """The states of `tally.judge` without the cells of `kernels`."""
    return {kind: {key: state for key, state in by.items() if key[2] not in kernels} for kind, by in states.items()}


def with_unlisted(found, states):
    """`states` with the state of every stored cell that `cells.py` no longer lists."""
    extra = {key: tally.time_state(sides["head"]) for key, sides in found.items() if key not in states["time"]}
    return dict(states, time={**states["time"], **extra})


class Run:
    """A stored run: its description, the rows of its cells as `report.read` gives them, the rows of its output
    comparison and the state of every cell that a run of its request measures."""

    def __init__(self, path):
        self.meta, *rows = lines_of(path)
        if self.meta.get("schema") not in (1, 2):
            raise SystemExit(f"{path}: stored by another table.py (schema {self.meta.get('schema')})")
        self.later = added_later(self.meta)
        self.found, self.outputs = by_cell([x for x in rows if x["kernel"] not in self.later])
        self.columns = [c for c in COLUMNS if c[0] in self.meta["platforms"]]
        states = tally.judge(self.found, self.outputs, self.columns, self.meta.get("kernels", ""))
        self.states = with_unlisted(self.found, without(states, self.later))
        # Not the cells that the gate leaves untimed on purpose (an odd width, a refusal).
        self.timed = {key: state for key, state in self.states["time"].items() if cells.is_timed(key[2], key[3])}

    def runs(self, key):
        return self.found.get(key, {}).get("head", [None, None])

    def only(self, chosen):
        """This run with the cells of the kernels that pass the test `chosen`."""
        part = copy.copy(self)
        part.timed = {key: state for key, state in self.timed.items() if chosen(key[2])}
        part.states = {kind: {key: state for key, state in by.items() if chosen(key[2])}
                       for kind, by in self.states.items()}
        return part


def stored(run):
    """What a stored run holds, for the person who stored it."""
    def counted(states):
        count = Counter(state for state, _ in states.values())
        return ", ".join(f"{count[s]} {s}" for s in tally.STATES)

    return (f"commit {run.meta['ref']}, run {run.meta['run']}\n"
            f"timed cells: {len(run.timed)}; {counted(run.timed)}\n"
            f"outputs: {len(run.states['output'])}; {counted(run.states['output'])}\n")


def crate_of(kernel):
    """The oxipix crate whose function a kernel measures."""
    names = [crate for crate, patterns in CRATES.items() if any(fnmatchcase(kernel, p) for p in patterns)]
    return names[0] if names else "imgproc"


def threads(mode):
    """The column a mode is printed in: `one` is the one-thread run, every other mode uses all threads."""
    return "1T" if mode == "one" else "all"


def short(state, reason):
    """What a cell without a verdict is called; a cell that a platform skips on purpose is `skipped`."""
    return SHORT.get(reason, "skipped" if state == UNMEASURED else state)


def rated_text(group):
    """The largest ratio among the cells in the worst state that has one, marked by that state; empty without one."""
    for worst, mark in RATED.items():
        ratios = [tally.ratio(runs[0]) for runs, (state, _) in group if state == worst]
        if ratios:
            return mark.format(tally.shown(max(ratios)))
    return ""


def group_text(group):
    """One cell of the kernel table from [(runs, (state, reason))]: the worst ratio, and how many cells have no
    verdict."""
    text = rated_text(group)
    rest = Counter(short(*state) for _, state in group if state[0] not in RATED)
    if len(rest) == 1 and not text:
        return next(iter(rest))
    other = ", ".join(f"{n} {name}" for name, n in sorted(rest.items()))
    return f"{text} ({other})" if text and other else text or other


def others(states):
    """`miss 3, unconfirmed 1 of 36 cells`: the cells that did not pass, the worst first. Empty when all pass."""
    count = Counter(state for state, _ in states)
    names = [f"{s} {count[s]}" for s in (ERROR, MISS, UNMEASURED, UNCONFIRMED) if count[s]]
    return f"{', '.join(names)} of {len(states)} cells" if names else ""


def kernel_verdict(run, keys):
    """The `Speed (5 %)` text of a kernel from all its timed cells."""
    states = [run.timed[key] for key in keys]
    if not states:
        return "not timed"
    if all(reason == tally.LACKS for _, reason in states):
        return "n/a"
    faster = all(tally.ratio(run.runs(key)[0]) < 1.0 for key in keys if run.timed[key][0] == PASS)
    return others(states) or ("faster" if faster else "parity")


def output_verdict(run, kernel):
    """The `Output` text of a kernel: its whole outputs against the rule of `accuracy.py`, on every build."""
    states = {key: state for key, state in run.states["output"].items() if key[2] == kernel}
    if not states:
        return "—"
    split = " ‡" if any(key in report.splits(run.outputs) for key in states) else ""
    return (others(list(states.values())) or "pass") + split


def named(kernel):
    return f"`{kernel}`{' ≈' if cells.is_nearest(kernel) else ''}"


def group_texts(run, keys):
    """The cells of one line of the kernel table: every column, with one thread and with all."""
    def group(column, name):
        return [(run.runs(k), run.timed[k]) for k in keys if k[:2] == column and threads(k[4]) == name]

    return [group_text(group(column, name)) for column in run.columns for name in THREADS]


def kernel_rows(run):
    """The lines of the kernel table."""
    by_kernel = {key[2]: [] for key in run.states["output"]}
    for key in run.timed:
        by_kernel.setdefault(key[2], []).append(key)
    for kernel, keys in sorted(by_kernel.items()):
        yield (f"| {named(kernel)} | {len({k[3] for k in keys})} | " + " | ".join(group_texts(run, keys))
               + f" | {kernel_verdict(run, keys)} | {output_verdict(run, kernel)} |\n")


def count_rows(run):
    """One line per column and thread setting: how many of its timed cells are in each state."""
    for column in run.columns:
        for name, title in THREADS.items():
            states = Counter(s for k, (s, _) in run.timed.items() if k[:2] == column and threads(k[4]) == name)
            numbers = [sum(states.values()), *(states[s] for s in tally.STATES)]
            yield f"| {COLUMNS[column]} | {title} | " + " | ".join(map(str, numbers)) + " |\n"


def kernels_where(kernels, test, every):
    """The kernels whose timed cells all (`every`) pass `test`, or of which one does."""
    return [k for k, found in kernels.items() if (all if every else any)(test(*x) for x in found)]


def kernel_counts(run):
    """The sentence that counts kernels by the states of their timed cells."""
    kernels = {}
    for key, (state, _) in run.timed.items():
        kernels.setdefault(key[2], []).append((state, tally.ratio(run.runs(key)[0])))
    passed = kernels_where(kernels, lambda state, r: state == PASS, True)
    faster = kernels_where(kernels, lambda state, r: state == PASS and r < 1.0, True)
    lost = kernels_where(kernels, lambda state, r: state in (MISS, ERROR), False)
    return (f"Timed kernels: {len(kernels)}. Pass (at most {BAR} of OpenCV's time) in every cell on every "
            f"platform: **{len(passed)}**, of which faster than OpenCV in every cell: {len(faster)}. With at least "
            f"one miss or error: **{len(lost)}**. Without a miss, and with at least one cell that is unconfirmed or "
            f"not measured: {len(kernels) - len(passed) - len(lost)}.")


def output_counts(run):
    """The sentence that counts the output comparisons."""
    states = Counter(state for state, _ in run.states["output"].values())
    if not states:
        return ""
    numbers = ", ".join(f"{states[s]} {s}" for s in tally.STATES if s != UNCONFIRMED)
    return f"\nWhole outputs compared (kernel, size and build): {sum(states.values())}; {numbers}.\n"


def untimed(run):
    """The line about the cells that the gate compares and leaves untimed on purpose."""
    pairs = sorted({key[2:4] for key in run.states["time"] if not cells.is_timed(key[2], key[3])})
    apart = sorted({f"`{kernel}`" for kernel, size in pairs if size != cells.ODD})
    if not pairs:
        return ""
    return (f"- {len(pairs)} kernel and size pairs are compared and not timed on purpose: the odd width "
            f"{cells.ODD}{' and ' if apart else ''}{', '.join(apart)}. They have no row of times.\n")


def without_verdict(run):
    """(kind, column, reason) -> the timed cells and the outputs that were not measured, as `kernel size` texts."""
    groups = {}
    for kind, by in (("time", run.timed), ("output", run.states["output"])):
        for key, (state, reason) in by.items():
            if state == UNMEASURED:
                groups.setdefault((kind, COLUMNS[key[:2]], reason), {})[f"`{key[2]}` {key[3]}"] = None
    return groups


def not_measured(run):
    """One line per reason and column with the timed cells and the outputs that have no verdict."""
    text = ""
    for (kind, column, reason), names in sorted(without_verdict(run).items()):
        rest = f" and {len(names) - tally.NAMES} more" if len(names) > tally.NAMES else ""
        text += f"- {kind}, {column}, {reason}: {', '.join(list(names)[:tally.NAMES])}{rest}\n"
    text += untimed(run)
    return f"\nNot measured:\n\n{text}" if text else ""


def highest_load(run, platform):
    """The highest 1-minute load average that a cell of `platform` saw during its rounds."""
    loads = [row["load_max"] for key, sides in run.found.items() if key[0] == platform for row in sides["head"]
             if row and "load_max" in row]
    return f"{max(loads):.1f}" if loads else "not recorded"


def platform_line(run, platform, p):
    cpu = "; ".join(p["cpu"]) or "processor not recorded"
    before = "{:.1f} to {:.1f}".format(*p["load_before"]) if p.get("load_before") else "not recorded"
    left = "".join(f"; {line}" for line in p.get("left_out", []))
    return (f"- **{PLATFORMS.get(platform, platform)}**: {cpu}; OpenCV {', '.join(p['opencv'])}; rustc "
            f"{', '.join(p['rustc'])}; measured {', '.join(p['measured']) or 'date not recorded'}; {p['jobs']} jobs; "
            f"load average before measuring {before}, highest during a cell {highest_load(run, platform)}{left}.\n")


def caption(run):
    """Where the numbers come from: run, commit, and per platform the processor, OpenCV, compiler, day and load."""
    meta = run.meta
    part = f", only the kernels `{meta['kernels']}`" if meta.get("kernels") else ""
    lines = [f"Measured by [`opencv-gate` run {meta['run']}]({RUNS}/{meta['run']}) on GitHub-hosted runners, oxipix "
             f"at commit `{meta['ref'][:7]}`{part}. Generated by `comparisons/opencv-gate/table.py` from "
             f"`{GATE}/main.jsonl`; do not edit by hand.\n\n"]
    return "".join(lines + [platform_line(run, name, p) for name, p in sorted(meta["platforms"].items())])


def summary(run):
    """A kernel block: caption, counts and one row per kernel."""
    names = [f"{COLUMNS[c]}: {t}" for c in run.columns for t in THREADS]
    return (caption(run) + "\n" + kernel_counts(run) + "\n\n"
            + "| Build | Threads | Timed cells | " + " | ".join(tally.STATES) + " |\n|---|---|" + "---:|" * 6 + "\n"
            + "".join(count_rows(run)) + output_counts(run) + not_measured(run) + "\n"
            + "| Kernel | Sizes | " + " | ".join(names) + " | Speed (5 %) | Output |\n"
            + "|---|---:|" + "---:|" * len(names) + "---|---|\n" + "".join(kernel_rows(run)))


def again_text(state, again):
    """The re-run of a cell above the bar."""
    if tally.ratio(again) is not None:
        return f", re-run {tally.shown(tally.ratio(again))}"
    return ", no second run" if again is None and state == MISS else ", second run failed" if again else ""


def cell_text(runs, state, reason):
    """One cell of the full table: `oxipix ms / OpenCV ms (ratio)`, with the re-run's ratio after it."""
    first, again = runs
    r = tally.ratio(first)
    if r is None or reason in cells.SKIPPED.values():
        return short(state, reason)
    times = f"{first['ox_ms']:.3f} / {first['ocv_ms']:.3f} ({tally.shown(r)})"
    text = (f"**{times}**" if state == MISS else times) + again_text(state, again)
    return text + (" ?" if state == UNCONFIRMED else "") + (" ≠" if reason == DIFFERENT else "")


def every_cell(run):
    """The `cells` block: the totals as the report of a run prints them, one row per kernel, size and mode, and the
    output comparison."""
    head = ("| Kernel | Size | Mode | " + " | ".join(COLUMNS[c] for c in run.columns) + " |\n"
            + "|---|---|---|" + "---:|" * len(run.columns) + "\n")
    rows = sorted({k[2:] for k in run.timed})
    body = [f"| {named(row[0])} | {row[1]} | {row[2]} | "
            + " | ".join(cell_text(run.runs(c + row), *run.timed[c + row]) if c + row in run.timed else ""
                         for c in run.columns) + " |\n" for row in rows]
    return (caption(run) + "\n" + tally.counts(run.states) + tally.split_line(run.states, report.splits(run.outputs))
            + not_measured(run) + "\n" + head + "".join(body) + report.output_table(run.outputs))


def blocks(run):
    crates = {crate: summary(run.only(lambda kernel, crate=crate: crate_of(kernel) == crate))
              for crate in ("imgproc", *CRATES)}
    return {"summary": summary(run), **crates, "cells": every_cell(run)}


def replaced(text, name, body):
    """`text` with the block `name` set to `body`; None when `text` has no such block."""
    begin, end = f"<!-- opencv-gate:{name}:begin -->", f"<!-- opencv-gate:{name}:end -->"
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
        if begin in text or end in text:
            raise SystemExit(f"the markers of the block `{name}` are not one ordered pair")
        return None
    return text[:text.index(begin) + len(begin)] + "\n" + body + text[text.index(end):]


def generated(text, rendered):
    """`text` with every block it has regenerated. Stops on a text without any block, or with an unknown one."""
    unknown = set(re.findall(r"<!-- opencv-gate:(\w+):begin -->", text)) - set(rendered)
    if unknown:
        raise SystemExit(f"unknown opencv-gate block: {', '.join(sorted(unknown))}")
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


def reported(path):
    """(column name, kernel, size, mode) -> the text of every cell of the ratio table in the report of a run."""
    found, names = {}, []
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.strip("|").split("|")]
        if line.startswith("| kernel | size | mode |"):
            names = parts[3:]
        elif names and not line.startswith("|"):
            break
        elif names and not line.startswith("|---"):
            row = (parts[0].removesuffix(" ≈"), *parts[1:3])
            found.update({(name, *row): text for name, text in zip(names, parts[3:]) if text})
    return found


def read_as(text):
    """(printed ratio, state) of a cell of a run's report; the state is None for a cell without a verdict."""
    ratio = re.match(r"\*{0,2}(\d+\.\d+)", text)
    number = ratio.group(1) if ratio else None
    if "≠" in text or not (ratio or text.startswith("**")):
        return number, None
    if text.startswith("**"):
        return number, MISS if ratio else ERROR
    return number, UNCONFIRMED if re.search(r" \?( |$)", text) else PASS


def compare(run, path):
    """The cells on which the stored run and the report of the same run (`table.md`) disagree, as lines of text."""
    theirs, lines = reported(path), []
    for key, (state, _) in sorted(run.timed.items()):
        text = theirs.pop((" ".join(key[:2]), *key[2:]), None)
        r = tally.ratio(run.runs(key)[0])
        mine = (tally.shown(r) if r is not None else None, state if state in (*RATED, ERROR) else None)
        if (key in run.found or text is not None) and (text is None or read_as(text) != mine):
            lines.append(f"{' '.join(key)}: stored {mine}, the report has {text!r}\n")
    return lines + [f"{' '.join(key)}: only in the report: {text!r}\n" for key, text in sorted(theirs.items())]


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, default=[REPO / f for f in FILES])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--check", action="store_true", help="change nothing; exit 1 when a block is out of date")
    ap.add_argument("--collect", type=Path, help="the downloaded artifacts of one run, to store as --results")
    ap.add_argument("--run", help="the id of the collected run")
    ap.add_argument("--kernels", default="", help="the kernel list of the collected run; empty for a whole run")
    ap.add_argument("--commit", help="the full hash that the collected run must have measured")
    ap.add_argument("--date", help="the day of a run whose env.txt has no `measured` line")
    ap.add_argument("--compare", type=Path, help="the table.md of the stored run (artifact ratio-table)")
    return ap.parse_args(argv)


def main(argv=None):
    a = arguments(argv)
    if a.collect:
        if not a.run:
            raise SystemExit("--collect needs --run")
        a.results.write_text("\n".join(collect(a.collect, a.run, a.date, a.kernels, a.commit)) + "\n")
        sys.stdout.write(stored(Run(a.results)))
        return 0
    if a.compare:
        lines = compare(Run(a.results), a.compare)
        sys.stderr.write("".join(lines))
        return 1 if lines else 0
    run = Run(a.results)
    if run.later:
        sys.stdout.write(f"added after this run, not measured yet: {', '.join(run.later)}\n")
    rendered, failed = blocks(run), 0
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
