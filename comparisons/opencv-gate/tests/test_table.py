"""The README tables (`table.py`): storing a run, the blocks it gives, and the check that catches a stale block."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accuracy  # noqa: E402
import cells  # noqa: E402
import table  # noqa: E402
import tally  # noqa: E402

REF = "a" * 40
ENV = ["OpenCV 5.1.0; rustc 1.101.0 (x 2026-12-22); Linux x86_64", f"ref {REF}; merge base {'b' * 40}",
       "cpu: Some CPU, 4 threads", "measured: 2026-12-26", "load before measuring: 1.50"]
X86 = ("linux-x86_64", "parallel")
SIZE = cells.T


def raw(kernel, r, mode="one", build="head-parallel", size=SIZE, **more):
    row = dict(kernel=kernel, size=size, build=build, mode=mode, ox_ms=r * 2.0, ocv_ms=2.0, r=r, load_max=1.0,
               rounds=9, parity=True)
    return dict(row, **more)


def output(kernel, size, found, build="head-parallel"):
    """A row of `accuracy.jsonl`."""
    return dict(accuracy.judge(kernel, found), kernel=kernel, size=size, build=build, modes=list(cells.MODES))


def job(root, name, rows=(), env=ENV, shard="0/1", outputs=()):
    (root / name).mkdir()
    (root / name / "env.txt").write_text("\n".join(env + [f"shard: {shard}"]) + "\n")
    (root / name / "raw.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    if outputs:
        (root / name / "accuracy.jsonl").write_text("".join(json.dumps(x) + "\n" for x in outputs))


class Stored(unittest.TestCase):
    """A run of the kernels `KERNELS` whose only rows are those of the Linux x86_64 job."""
    KERNELS = "canny"

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.results = self.root / "main.jsonl"
        # REF is no real commit: it lists what the checkout lists.
        self.replace(table, "listed_at", lambda ref: sorted({k for k, _ in cells.pairs()}))

    def replace(self, owner, name, value):
        patch = mock.patch.object(owner, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    def add_later(self, *kernels):
        """Lists more kernels in `cells.py`, after the run was stored."""
        self.replace(cells, "TABLE", [*cells.TABLE, ([cells.T, cells.ODD], list(kernels))])

    def collect(self, *more):
        args = ["--collect", str(self.artifacts), "--run", "42", "--results", str(self.results), *more]
        self.said = io.StringIO()
        with contextlib.redirect_stdout(self.said):
            return table.main([*args, "--kernels", self.KERNELS])

    def stored(self, rows, outputs=(), env=ENV):
        job(self.artifacts, "gate-linux-x86_64-0", rows, env, outputs=outputs)
        job(self.artifacts, "gate-linux-arm64-0")
        job(self.artifacts, "gate-macos-arm64-0")
        self.collect()
        return table.Run(self.results)

    def line(self, run, kernel="canny"):
        """The row of `kernel` in the kernel table, as the texts of its cells."""
        row = next(x for x in table.summary(run).splitlines() if x.startswith(f"| `{kernel}`"))
        return [text.strip() for text in row.strip("|").split("|")]


class Collect(Stored):
    def test_keeps_the_unrounded_times_of_the_measured_ref_and_its_re_run(self):
        rows = [raw("canny", 1.2), raw("canny", 1.0, rerun=True), raw("canny", 9.0, build="base-parallel")]
        run = self.stored(rows)
        first, again = run.runs((*X86, "canny", SIZE, "one"))
        self.assertEqual((first["ox_ms"], first["ocv_ms"], again["ox_ms"]), (2.4, 2.0, 2.0))
        self.assertEqual(len(run.found), 1)
        self.assertEqual((run.meta["run"], run.meta["ref"], run.meta["kernels"]), ("42", REF, "canny"))

    def test_records_what_the_platform_ran_on(self):
        left = "head-parallel: no 'blurinto' kernels at this ref (error[E0425])"
        run = self.stored([raw("canny", 1.0)], env=ENV + [left, "base-parallel: no 'page' kernels at this ref ()"])
        self.assertEqual(run.meta["platforms"]["linux-x86_64"],
                         dict(cpu=["Some CPU, 4 threads (1 of 1 jobs)"], jobs=1, measured=["2026-12-26"],
                              opencv=["5.1.0"], os=["Linux x86_64"], rustc=["1.101.0 (x 2026-12-22)"],
                              load_before=[1.5, 1.5], left_out=[left]))

    def test_stops_when_the_jobs_measure_different_commits(self):
        job(self.artifacts, "gate-linux-x86_64-0", [raw("canny", 1.0)])
        job(self.artifacts, "gate-linux-arm64-0", env=ENV[:1] + ["ref " + "c" * 40])
        job(self.artifacts, "gate-macos-arm64-0")
        with self.assertRaisesRegex(SystemExit, "one commit"):
            self.collect()

    def test_stops_when_the_run_did_not_measure_the_commit_asked_for(self):
        for name in ("linux-x86_64", "linux-arm64", "macos-arm64"):
            job(self.artifacts, f"gate-{name}-0")
        with self.assertRaisesRegex(SystemExit, f"the jobs measure {REF}, not {'d' * 40}"):
            self.collect("--commit", "d" * 40)
        self.assertEqual(self.collect("--commit", REF), 0)

    def test_says_what_it_stored(self):
        self.stored([raw("canny", 1.2), raw("canny", 1.0, rerun=True), raw("canny", 0.9, mode="all")])
        self.assertEqual(self.said.getvalue(), f"commit {REF}, run 42\n"
                         "timed cells: 72; 1 pass, 1 unconfirmed, 0 miss, 0 error, 70 not measured\n"
                         "outputs: 0; 0 pass, 0 unconfirmed, 0 miss, 0 error, 0 not measured\n")

    def test_stops_when_a_platform_has_no_job(self):
        job(self.artifacts, "gate-linux-x86_64-0", [raw("canny", 1.0)])
        with self.assertRaisesRegex(SystemExit, "no job of: linux-arm64, macos-arm64"):
            self.collect()

    def test_stops_when_a_shard_is_absent(self):
        job(self.artifacts, "gate-linux-x86_64-0", [raw("canny", 1.0)], shard="0/2")
        job(self.artifacts, "gate-linux-arm64-0")
        job(self.artifacts, "gate-macos-arm64-0")
        with self.assertRaisesRegex(SystemExit, "shards"):
            self.collect()

    def test_stores_the_same_bytes_twice(self):
        self.stored([raw("canny", 1.2), raw("canny", 1.0, rerun=True)])
        before = self.results.read_bytes()
        self.collect()
        self.assertEqual(self.results.read_bytes(), before)


class ListedKernels(Stored):
    """`--collect` against a real repository, whose only commit lists other kernels than the checkout."""

    def setUp(self):
        listed_at = table.listed_at
        super().setUp()
        self.replace(table, "listed_at", listed_at)
        self.replace(table, "REPO", self.root / "repo")
        gate = table.REPO / "comparisons/opencv-gate"
        gate.mkdir(parents=True)
        source = Path(cells.__file__).read_text()
        (gate / "cells.py").write_text(source + '\nTABLE = [([T], ["old_b", "old_a"]), ([S], ["old_a"])]\n')
        self.git("init", "-q")
        self.git("add", "comparisons/opencv-gate/cells.py")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-qm",
                 "t")
        (gate / "cells.py").write_text(source)

    def git(self, *more):
        return subprocess.run(["git", "-C", str(table.REPO), *more], check=True, capture_output=True, text=True).stdout

    def measure(self, ref):
        for name in ("linux-x86_64", "linux-arm64", "macos-arm64"):
            job(self.artifacts, f"gate-{name}-0", env=ENV[:1] + [f"ref {ref}"])

    def test_come_from_the_measured_commit_and_not_from_the_checkout_or_the_rows(self):
        self.measure(self.git("rev-parse", "HEAD").strip())
        self.collect()
        meta = json.loads(self.results.read_text().splitlines()[0])
        self.assertEqual((meta["listed_kernels"], meta["kernels"]), (["old_a", "old_b"], "canny"))

    def test_an_unavailable_commit_stops_and_stores_nothing(self):
        self.measure(REF)
        with self.assertRaisesRegex(SystemExit, f"git fetch origin {REF}"):
            self.collect()
        self.assertFalse(self.results.exists())


class Blocks(Stored):
    def test_the_caption_names_run_commit_kernels_processor_opencv_day_and_load(self):
        text = table.summary(self.stored([raw("canny", 1.0, load_max=2.25)]))
        self.assertIn("[`opencv-gate` run 42](https://github.com/yasuomaidana/oxipix/actions/runs/42)", text)
        self.assertIn("at commit `aaaaaaa`, only the kernels `canny`.", text)
        self.assertIn("- **Linux x86_64**: Some CPU, 4 threads (1 of 1 jobs); OpenCV 5.1.0; rustc 1.101.0 "
                      "(x 2026-12-22); measured 2026-12-26; 1 jobs; load average before measuring 1.5 to 1.5, "
                      "highest during a cell 2.2.", text)

    def test_a_kernel_row_shows_the_worst_ratio_per_thread_setting(self):
        rows = [raw("canny", 0.8, size=s, mode=m) for s in cells.STD + [cells.TUT] for m in cells.MODES]
        rows += [raw("canny", 1.3, mode="all"), raw("canny", 1.3, mode="all", rerun=True)]
        line = self.line(self.stored(rows))
        self.assertEqual(line[:2] + line[8:], ["`canny`", "6", "0.80", "**1.30**", "miss 1, not measured 54 of 72 cells",
                                               "—"])
        self.assertEqual(set(line[2:8]), {"missing"})

    def test_an_unconfirmed_cell_is_marked_and_is_neither_a_pass_nor_a_miss(self):
        rows = [raw("canny", 1.3), raw("canny", 1.0, rerun=True), raw("canny", 0.5, size=cells.S)]
        run = self.stored(rows)
        self.assertEqual(self.line(run)[8], "1.30 ? (4 missing)")
        self.assertIn("unconfirmed 1 of 72 cells", self.line(run)[10])
        self.assertIn("| Linux x86_64 | 1 thread | 6 | 1 | 1 | 0 | 0 | 4 |\n", table.summary(run))
        self.assertIn("| 2.600 / 2.000 (1.30), re-run 1.00 ? |", table.every_cell(run))

    def test_a_miss_outranks_an_unconfirmed_cell_and_a_pass_in_one_group(self):
        cell = lambda r, again=None: ([dict(ox_ms=r, ocv_ms=1.0, parity=True), again and dict(ox_ms=again, ocv_ms=1.0)],
                                      tally.time_state([dict(ox_ms=r, ocv_ms=1.0, parity=True),
                                                        again and dict(ox_ms=again, ocv_ms=1.0)]))  # noqa: E731
        self.assertEqual(table.group_text([cell(0.5), cell(1.04)]), "1.04")
        self.assertEqual(table.group_text([cell(1.9, 1.0), cell(0.5)]), "1.90 ?")
        self.assertEqual(table.group_text([cell(1.9, 1.0), cell(1.2, 1.2), cell(0.5)]), "**1.20**")
        self.assertEqual(table.group_text([]), "")

    def test_cells_without_a_verdict_are_named_and_never_read_as_a_pass(self):
        state = lambda first: ([first, None], tally.time_state([first, None]))  # noqa: E731
        lacks, crash = state({"error": "unavailable at this ref: canny"}), state({"error": "panic"})
        other = state(dict(ox_ms=0.5, ocv_ms=1.0, parity=False))
        self.assertEqual(table.group_text([lacks, lacks]), "n/a")
        self.assertEqual(table.group_text([crash]), "**error**")
        self.assertEqual(table.group_text([other, state(None)]), "1 missing, 1 ≠")
        self.assertEqual(table.group_text([state(dict(ox_ms=0.5, ocv_ms=1.0, parity=True)), crash, lacks]),
                         "0.50 (1 **error**, 1 n/a)")
        self.assertEqual(table.cell_text(*other[0:1], *other[1]), "0.500 / 1.000 (0.50) ≠")
        self.assertEqual(table.cell_text([dict(ox_ms=1.3, ocv_ms=1.0, parity=True), None], tally.MISS, ""),
                         "**1.300 / 1.000 (1.30)**, no second run")

    def test_a_kernel_that_the_ref_lacks_on_every_platform_reads_n_a(self):
        lacks = {"error": "unavailable at this ref: canny"}
        run = table.Run.__new__(table.Run)
        run.timed = {(*X86, "canny", SIZE, "one"): tally.time_state([lacks, None])}
        self.assertEqual(table.kernel_verdict(run, list(run.timed)), "n/a")

    def every_cell_of_canny(self, builds):
        """Exactly at OpenCV's time at the smallest size, faster at the others."""
        ratio = {size: 0.8 for size in cells.STD + [cells.TUT]} | {cells.S: 1.0}
        return [raw("canny", r, size=size, mode=mode, build=f"head-{build}")
                for size, r in ratio.items() for mode in cells.MODES for build in builds]

    def test_the_counts_are_computed_from_the_cells(self):
        for name, builds in (("linux-x86_64", ["parallel"]), ("linux-arm64", ["parallel"]), ("macos-arm64", ["pool", "nopool"])):
            job(self.artifacts, f"gate-{name}-0", self.every_cell_of_canny(builds))
        self.collect()
        run = table.Run(self.results)
        self.assertEqual(self.line(run)[2:], ["1.00", "1.00"] * 4 + ["parity", "—"])
        self.assertIn("Timed kernels: 1. Pass (at most 1.05 of OpenCV's time) in every cell on every platform: "
                      "**1**, of which faster than OpenCV in every cell: 0. With at least one miss or error: **0**.",
                      table.kernel_counts(run))
        self.assertIn("| macOS arm64, no `apple-pool` | all threads | 12 | 12 | 0 | 0 | 0 | 0 |\n", table.summary(run))
        self.assertNotIn("Not measured", table.summary(run))


class Pages(Stored):
    KERNELS = "page_gray,page_planes,page_panorama_apart"

    def run_of_pages(self):
        good = {"max": 1, "p999": 1}
        outputs = [output("page_gray", s, good) for s in cells.PAGES] + [output("page_gray", cells.ODD, dict(good, max=40))]
        outputs += [output("page_planes", s, {"off": 0.0}) for s in cells.PAGES + [cells.ODD]]
        rows = [raw(k, 0.9, size=s, mode=m) for k in ("page_gray", "page_planes") for s in cells.PAGES for m in cells.MODES]
        return self.stored(rows, outputs)

    def test_the_output_comparison_is_stored_and_judged_by_the_rule_of_the_gate(self):
        good = output("page_gray", cells.A4, {"max": 1, "p999": 1})
        run = self.stored([], outputs=[good, output("page_gray", cells.ODD, {"max": 40, "p999": 1})])
        states = {key[3]: state[0] for key, state in run.states["output"].items() if key[:3] == (*X86, "page_gray")}
        self.assertEqual((states[cells.A4], states[cells.ODD]), (tally.PASS, tally.MISS))

    def test_an_output_over_its_limit_is_a_miss_of_the_kernel_beside_a_time_that_passes(self):
        run = self.run_of_pages()
        self.assertEqual(self.line(run, "page_gray")[8:], ["0.90", "0.90", "not measured 27 of 36 cells",
                                                           "miss 1, not measured 12 of 16 cells"])
        self.assertIn("Whole outputs compared (kernel, size and build): 44; 7 pass, 1 miss, 0 error, 36 not measured.",
                      table.summary(run))
        self.assertIn("| page_gray | 1241x1754 | every sample within 12 levels | **max 40** ❗", table.every_cell(run))

    def test_a_nearest_pipeline_is_marked_and_untimed_cells_have_a_stated_reason(self):
        run = self.run_of_pages()
        self.assertEqual(self.line(run, "page_planes")[1], "3")
        self.assertEqual(self.line(run, "page_panorama_apart")[1:3] + self.line(run, "page_panorama_apart")[10:],
                         ["0", "", "not timed", "not measured 12 of 12 cells"])
        self.assertIn("- 5 kernel and size pairs are compared and not timed on purpose: the odd width 1241x1754 and "
                      "`page_panorama_apart`. They have no row of times.\n", table.summary(run))
        self.assertNotIn("| `page_gray` | 1241x1754 |", table.every_cell(run))

    def test_a_crate_block_has_the_kernels_of_its_crate_only(self):
        self.run_of_pages()
        rendered = table.blocks(table.Run(self.results))
        self.assertIn("| `page_planes` ≈ |", rendered["mosaic"])
        self.assertNotIn("`page_gray`", rendered["mosaic"])
        self.assertIn("| `page_gray` |", rendered["imgproc"])
        self.assertNotIn("`page_planes`", rendered["imgproc"])
        self.assertIn("| `page_gray` |", rendered["summary"])
        self.assertIn("| `page_planes` ≈ |", rendered["summary"])


class WholeRun(Stored):
    KERNELS = ""

    def test_every_kernel_of_the_gate_has_a_row_in_the_summary_and_in_one_crate_block(self):
        self.stored([raw("canny", 0.8)])
        rendered = table.blocks(table.Run(self.results))
        for kernel in {k for k, _ in cells.pairs()}:
            row = f"| `{kernel}`{' ≈' if cells.is_nearest(kernel) else ''} |"
            self.assertIn(row, rendered["summary"])
            self.assertEqual([name for name in ("imgproc", "mosaic", "vectorize") if row in rendered[name]],
                             [table.crate_of(kernel)])
        self.assertNotIn("only the kernels", rendered["summary"])

    def test_a_cell_that_a_platform_skips_on_purpose_is_named_with_its_reason(self):
        self.addCleanup(setattr, cells, "SKIPPED", cells.SKIPPED)
        cells.SKIPPED = {("macos-arm64", f"contours_dense {cells.HD}"): "OpenCV needs over 20 s per call"}
        run = self.stored([raw("canny", 0.8)])
        key = ("macos-arm64", "pool", "contours_dense", cells.HD, "one")
        self.assertEqual(table.cell_text(run.runs(key), *run.timed[key]), "skipped")
        self.assertIn("- time, macOS arm64, OpenCV needs over 20 s per call: `contours_dense` 1920x1080\n",
                      table.summary(run))

    def test_a_stored_cell_that_the_gate_no_longer_lists_keeps_its_row(self):
        run = self.stored([raw("gone_kernel", 1.3)])
        self.assertEqual(self.line(run, "gone_kernel")[8], "**1.30**")

    def test_a_kernel_added_after_the_run_changes_no_block(self):
        before = table.blocks(self.stored([raw("canny", 0.8)]))
        self.add_later("later_kernel", "page_later")
        self.replace(accuracy, "RULE_OF", {**accuracy.RULE_OF, "page_later": accuracy.RULE_OF["page_gray"]})
        run = table.Run(self.results)
        self.assertEqual(run.later, ["later_kernel", "page_later"])
        self.assertEqual(table.blocks(run), before)

    def test_a_listed_kernel_without_any_row_and_a_new_size_of_it_are_missing(self):
        self.stored([raw("canny", 0.8)])
        self.replace(cells, "TABLE", [*cells.TABLE, (["10x10"], ["otsu"])])
        run = table.Run(self.results)
        self.assertEqual(run.later, [])
        for size in (cells.T, "10x10"):
            self.assertEqual(run.timed[(*X86, "otsu", size, "one")], (tally.UNMEASURED, "no result"))
        self.assertIn("missing", self.line(run, "otsu"))

    def test_a_file_without_the_list_judges_every_kernel(self):
        self.stored([raw("canny", 0.8)])
        meta, *rows = self.results.read_text().splitlines(True)
        meta = {k: v for k, v in json.loads(meta).items() if k != "listed_kernels"}
        self.results.write_text(json.dumps(meta) + "\n" + "".join(rows))
        self.add_later("later_kernel")
        run = table.Run(self.results)
        self.assertEqual(run.later, [])
        self.assertIn("missing", self.line(run, "later_kernel"))


class Compare(Stored):
    HEAD = "| kernel | size | mode | linux-x86_64 parallel |\n|---|---|---|---:|\n"

    def differences(self, *cells_of_the_report):
        run = self.stored([raw("canny", 1.3), raw("canny", 1.0, rerun=True), raw("canny", 0.874, mode="all"),
                           raw("canny", 1.2, mode="direct")])
        report = self.root / "table.md"
        report.write_text("## Totals\n\n| time | x |\n\n" + self.HEAD + "".join(
            f"| canny | {SIZE} | {mode} | {text} |\n" for mode, text in zip(("one", "all", "direct"), cells_of_the_report)))
        return table.compare(run, report)

    def test_agrees_with_the_report_of_the_same_run(self):
        self.assertEqual(self.differences("1.30 (1.00) ? ×1.02", "0.87", "**1.20** ❗ (no second run)"), [])

    def test_names_a_cell_that_the_report_reads_otherwise(self):
        lines = self.differences("1.30 (1.00)", "0.88", "1.20")
        self.assertEqual([line.split(":")[0] for line in lines],
                         [f"linux-x86_64 parallel canny {SIZE} {mode}" for mode in ("all", "direct", "one")])

    def test_names_a_cell_that_only_one_side_has(self):
        lines = self.differences("1.30 (1.00) ?", "0.87")
        self.assertEqual(len(lines), 1)
        self.assertIn("direct: stored ('1.20', 'miss'), the report has None", lines[0])


class Check(Stored):
    def setUp(self):
        super().setUp()
        self.stored([raw("canny", 0.8)])
        self.page = self.root / "README.md"
        self.page.write_text("before\n<!-- opencv-gate:summary:begin -->\nold\n<!-- opencv-gate:summary:end -->\nafter\n")

    def run_table(self, *more):
        self.said = io.StringIO()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(self.said):
            return table.main(["--results", str(self.results), str(self.page), *more])

    def test_a_stale_block_fails_the_check_and_is_left_alone(self):
        before = self.page.read_text()
        self.assertEqual(self.run_table("--check"), 1)
        self.assertEqual(self.page.read_text(), before)

    def test_writing_makes_the_check_pass_and_keeps_the_text_around_the_block(self):
        self.assertEqual(self.run_table(), 0)
        self.assertEqual(self.run_table("--check"), 0)
        text = self.page.read_text()
        self.assertTrue(text.startswith("before\n<!-- opencv-gate:summary:begin -->\nMeasured by"))
        self.assertTrue(text.endswith("<!-- opencv-gate:summary:end -->\nafter\n"))

    def test_writing_twice_changes_nothing(self):
        self.run_table()
        first = self.page.read_bytes()
        self.run_table()
        self.assertEqual(self.page.read_bytes(), first)

    def test_a_hand_edit_of_one_number_fails_the_check(self):
        self.run_table()
        self.page.write_text(self.page.read_text().replace("| 0.80 ", "| 0.79 ", 1))
        self.assertEqual(self.run_table("--check"), 1)

    def test_a_kernel_added_after_the_run_is_named_and_does_not_fail_the_check(self):
        self.KERNELS = "canny*"
        self.collect()
        self.run_table()
        self.assertEqual(self.said.getvalue(), "")
        before = self.page.read_bytes()
        # The request of the stored run leaves `other_later` out.
        self.add_later("canny_later", "canny_again", "other_later")
        for more in (["--check"], []):
            self.assertEqual(self.run_table(*more), 0)
            self.assertEqual(self.said.getvalue(), "added after this run, not measured yet: canny_again, canny_later\n")
            self.assertEqual(self.page.read_bytes(), before)

    def test_a_missing_cell_of_a_listed_kernel_still_fails_the_check(self):
        self.run_table()
        self.replace(cells, "TABLE", [*cells.TABLE, (["10x10"], ["canny"])])
        self.assertEqual(self.run_table("--check"), 1)
        self.assertEqual(self.said.getvalue(), "")

    def test_a_file_without_a_block_stops(self):
        self.page.write_text("no block\n")
        with self.assertRaisesRegex(SystemExit, "no opencv-gate block"):
            self.run_table("--check")

    def test_a_block_without_its_end_stops(self):
        self.page.write_text("<!-- opencv-gate:summary:begin -->\n")
        with self.assertRaisesRegex(SystemExit, "not one ordered pair"):
            self.run_table()

    def test_a_block_with_an_unknown_name_stops(self):
        self.page.write_text(self.page.read_text().replace("summary", "sumary"))
        with self.assertRaisesRegex(SystemExit, "unknown opencv-gate block: sumary"):
            self.run_table()


if __name__ == "__main__":
    unittest.main()
